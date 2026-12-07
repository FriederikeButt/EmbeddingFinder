"""Exact annealing cost: the number of harmful errors of low weight (host, inner code and m are parameters).

Side "X" (X-type vectors, Z errors; trivial label |0>):
  constraints on an X-type vector v: v = 0 on |0>, equal on Bell pairs, constant on Z-GHZ, even on X-GHZ; v|S_c in Q_X
  on every copy c.
  D_X = {g in rowspace H_X : constraints} (host checks),  W_X = {g in ker H_Z : constraints} (checks + spectators).
  target x_t in ker H_Z with the outside constraints and x_t|S in X-bar_t + Q_X^m.
  A Z error e on non-|0> qubits is undetected by D_X iff its check-coefficient functional lies in the constraint span;
  harmful for target t iff x_t . e = 1.
Counts are exact for weights 1 and 2 and for weight 3 in both models (pairs
(a < b), members c > b of the group of residue r_a + r_b) and weight 4
in the W model only (pairs bucketed by spectator residue, disjoint pairs of pairs, each 4-set counted 3 times).
``wmax = len(W)``: W = (3, 1) gives the d_t = 3 cost; (3, 2, 1) d_t = 4; (30, 10, 3, 1) d_t = 5.  Mode "checks": each target's representative is optimised over x_t + W_X (best
representative; exact enumeration when the residue rank is <= 14, otherwise x_t itself, so the cost can then be > 0 for
a valid state: flagged in ``rank_pat``).  Mode "checks+spectators": rep-independent.
Cost = sum over sides, targets and w <= wmax of W_w #harmful(weight w) + 500 #C1 failures
       + lam_z f_Z (number of |0>-fixed spectators; guidance).
Cost 0 (with lam_z f_Z removed) <=> escape >= wmax + 1 for every target in the chosen detector model.
``h_any[w]`` (W model) = number of W-undetected supports of weight w that flip some target (``verify``'s
``harm_counts`` definition); ``witnesses(st, detectors, wmax)`` lists harmful supports for targeted moves.  Every result is
re-checked by ``verify()``.
"""
from __future__ import annotations

from typing import Dict

import numpy as np

from .. import gf2
from ..gf2 import IntBasis, affine_solve_int, combine, popcount, toint
from .state import GX, GZ, O, P

__all__ = ["Evaluator", "cost_of"]

_AMAT: Dict[int, np.ndarray] = {}


def _amat(r: int) -> np.ndarray:
    if r not in _AMAT:
        _AMAT[r] = ((np.arange(2 ** r)[:, None] >> np.arange(r)[None, :]) & 1).astype(np.int32)
    return _AMAT[r]


def constraints(st: dict, t: str):
    triv = O if t == "X" else P
    cons = [(i,) for i, k in enumerate(st["kind"]) if k == triv]
    cons += [tuple(p) for p in st["pairs"]]
    for typ, (a, b, c) in st["ghz"]:
        if (typ == "Z") == (t == "X"):
            cons += [(a, b), (b, c)]
        else:
            cons.append((a, b, c))
    return cons


class Evaluator:
    def __init__(self, host, inner, m: int, place: dict):
        self.host, self.inner, self.m, self.n, self.nq = host, inner, m, host.n, inner.n
        QXm, QZm, LXm, LZm = inner.multi(m)
        self.sd = {}
        for t in ("X", "Z"):
            chk = host.HX if t == "X" else host.HZ
            N = gf2.nullspace(host.HZ if t == "X" else host.HX)
            Q = QXm if t == "X" else QZm
            self.sd[t] = dict(ccol=[toint(chk[:, i]) for i in range(self.n)], nchk=chk.shape[0], rchk=gf2.rank(chk),
                              ncol=[toint(N[:, i]) for i in range(self.n)], nrows=[toint(r) for r in N],
                              nn=N.shape[0], Qperp=gf2.nullspace(Q), L=LXm if t == "X" else LZm)
        self.set_place(place)

    def set_place(self, place: dict) -> None:
        self.place = dict(place)
        for t in ("X", "Z"):
            sd = self.sd[t]
            Pc, Pn, Sr = [], [], [[] for _ in range(self.m)]
            for w in sd["Qperp"]:
                vc = vn = 0
                for qb, pos in self.place.items():
                    if w[pos]:
                        vc ^= sd["ccol"][qb]
                        vn ^= sd["ncol"][qb]
                Pc.append(vc)
                Pn.append(vn)
                for j in range(self.m):
                    Sr[j].append((vn, int(sd["L"][j].astype(np.int64) @ w.astype(np.int64)) % 2))
            sd["Pc"], sd["Pn"], sd["Sr"] = Pc, Pn, Sr

    def _residues(self, st: dict, t: str):
        """constraint bases, target representatives x0, dims, allowed qubits, residues rc (checks), rn (W), target
        bits xb"""
        sd, m = self.sd[t], self.m
        Uc, Un = IntBasis(), IntBasis()
        tg = []
        for c in constraints(st, t):
            vc = vn = 0
            for i in c:
                vc ^= sd["ccol"][i]
                vn ^= sd["ncol"][i]
            Uc.add(vc)
            Un.add(vn)
            tg.append((vn, 0))
        for v in sd["Pc"]:
            Uc.add(v)
        for v in sd["Pn"]:
            Un.add(v)
        x0 = []
        for j in range(m):
            beta = affine_solve_int(tg + sd["Sr"][j])
            x0.append(combine(beta, sd["nrows"]) if beta is not None else None)
        dimD = (sd["nchk"] - len(Uc.piv)) - (sd["nchk"] - sd["rchk"])
        dimW = sd["nn"] - len(Un.piv)
        triv = O if t == "X" else P
        allowed = [i for i, k in enumerate(st["kind"]) if k != triv]
        rc = {i: Uc.reduce(sd["ccol"][i]) for i in allowed}
        rn = {i: Un.reduce(sd["ncol"][i]) for i in allowed}
        xb = {}
        for i in allowed:
            b = 0
            for j in range(m):
                if x0[j] is None or (x0[j] >> i) & 1:
                    b |= 1 << j
            xb[i] = b
        return x0, dimD, dimW, allowed, rc, rn, xb

    def side(self, st: dict, t: str, W=(3.0, 1.0), w4: bool = True) -> dict:
        """counts for one side; ``wmax = len(W)``; weight 4 only if ``w4`` (W model)"""
        m = self.m
        wmax = len(W)
        x0, dimD, dimW, allowed, rc, rn, xb = self._residues(st, t)
        pat: Dict[tuple, int] = {}                     # (spectator residue, target bits, weight) -> count
        groups: Dict[int, list] = {}
        for i in allowed:
            groups.setdefault(rc[i], []).append(i)
        for i in groups.get(0, []):
            key = (rn[i], xb[i], 1)
            pat[key] = pat.get(key, 0) + 1
        for g in groups.values():
            sub: Dict[tuple, int] = {}
            for i in g:
                k_ = (rn[i], xb[i])
                sub[k_] = sub.get(k_, 0) + 1
            items = list(sub.items())
            for a in range(len(items)):
                (ra, xa), ca = items[a]
                if ca > 1:
                    pat[(0, 0, 2)] = pat.get((0, 0, 2), 0) + ca * (ca - 1) // 2
                for b in range(a + 1, len(items)):
                    (rb, xb_), cb = items[b]
                    key = (ra ^ rb, xa ^ xb_, 2)
                    pat[key] = pat.get(key, 0) + ca * cb
        if wmax >= 3:                                  # weight 3: undetected by D (rc sum 0); key keeps the W residue
            pos = {i: k for k, i in enumerate(allowed)}
            L = len(allowed)
            for a in range(L):
                i = allowed[a]
                rci, rni, xi = rc[i], rn[i], xb[i]
                for b in range(a + 1, L):
                    j = allowed[b]
                    g = groups.get(rci ^ rc[j])
                    if not g:
                        continue
                    rij, xij = rni ^ rn[j], xi ^ xb[j]
                    for k in g:
                        if pos[k] > b:
                            key = (rij ^ rn[k], xij ^ xb[k], 3)
                            pat[key] = pat.get(key, 0) + 1
        h_spec = [[0] * wmax for _ in range(m)]
        h_any = [0] * wmax
        for (r, x, w), c in pat.items():
            if r == 0:
                if x:
                    h_any[w - 1] += c
                for j in range(m):
                    if (x >> j) & 1:
                        h_spec[j][w - 1] += c
        if wmax >= 4 and w4:                           # weight 4, W model: pairs bucketed by W residue
            bk: Dict[int, list] = {}
            L = len(allowed)
            for a in range(L):
                i = allowed[a]
                for b in range(a + 1, L):
                    j = allowed[b]
                    bk.setdefault(rn[i] ^ rn[j], []).append((i, j, xb[i] ^ xb[j]))
            c4: Dict[int, int] = {}
            for lst in bk.values():
                nl = len(lst)
                for u in range(nl):
                    i, j, yu = lst[u]
                    for v in range(u + 1, nl):
                        k, l, yv = lst[v]
                        y = yu ^ yv
                        if y and k != i and k != j and l != i and l != j:
                            c4[y] = c4.get(y, 0) + 1
            for y, c in c4.items():
                c //= 3
                h_any[3] += c
                for j in range(m):
                    if (y >> j) & 1:
                        h_spec[j][3] += c
        Bp = IntBasis(r for (r, x, w) in pat if r)     # checks model (weights <= 3): best representative
        piv = sorted(Bp.piv)
        rr = len(piv)
        keys = list(pat)
        h_chk = []
        if keys and 0 < rr <= 14:
            M = np.array([[(r >> p) & 1 for p in piv] for (r, x, w) in keys], np.int32)
            AM = (_amat(rr) @ M.T) % 2
            cw = np.array([pat[k] * W[k[2] - 1] for k in keys], float)
        cc = np.array([pat[k] for k in keys])
        ww = np.array([k[2] for k in keys])
        for j in range(m):
            xv = np.array([(x >> j) & 1 for (r, x, w) in keys], np.int32)
            if not keys:
                h_chk.append([0] * wmax)
                continue
            if rr == 0 or rr > 14:
                hv = xv.astype(bool)
            else:
                harm = (AM + xv[None, :]) % 2
                hv = harm[int(np.argmin(harm @ cw))].astype(bool)
            h_chk.append([int(cc[hv & (ww == w)].sum()) for w in range(1, wmax + 1)])
        return dict(x0=x0, h_spec=h_spec, h_chk=h_chk, h_any=h_any, f=dimW - dimD, dimD=dimD, dimW=dimW,
                    rank_pat=rr, wmax=wmax, w4=bool(w4 and wmax >= 4))

    def side_w(self, st: dict, t: str, W=(3.0, 1.0), w4: bool = True) -> dict:
        """W-model fast path: the same h_spec, h_any, x0, f, dimD, dimW as ``side``
        (asserted equal in tests/test_bb72_speed.py) without the checks-model work: no column reductions against the
        check basis (only its rank, for dim D), errors grouped by the W residue directly; h_chk = None."""
        sd, m = self.sd[t], self.m
        wmax = len(W)
        Uc, Un = IntBasis(), IntBasis()
        tg = []
        ccol, ncol = sd["ccol"], sd["ncol"]
        for c in constraints(st, t):
            vc = vn = 0
            for i in c:
                vc ^= ccol[i]
                vn ^= ncol[i]
            Uc.add(vc)
            Un.add(vn)
            tg.append((vn, 0))
        for v in sd["Pc"]:
            Uc.add(v)
        for v in sd["Pn"]:
            Un.add(v)
        x0 = []
        for j in range(m):
            beta = affine_solve_int(tg + sd["Sr"][j])
            x0.append(combine(beta, sd["nrows"]) if beta is not None else None)
        dimD = (sd["nchk"] - len(Uc.piv)) - (sd["nchk"] - sd["rchk"])
        dimW = sd["nn"] - len(Un.piv)
        triv = O if t == "X" else P
        allowed = [i for i, k in enumerate(st["kind"]) if k != triv]
        red = Un.reduce
        rn = {i: red(ncol[i]) for i in allowed}
        full = (1 << m) - 1
        xb = {}
        for i in allowed:
            b = 0
            for j in range(m):
                if x0[j] is None or (x0[j] >> i) & 1:
                    b |= 1 << j
            xb[i] = b
        h_spec = [[0] * wmax for _ in range(m)]
        h_any = [0] * wmax
        groups: Dict[int, list] = {}
        for i in allowed:
            groups.setdefault(rn[i], []).append(i)

        def add(y, w, c=1):
            if y:
                h_any[w - 1] += c
                for j in range(m):
                    if (y >> j) & 1:
                        h_spec[j][w - 1] += c
        for i in groups.get(0, []):
            add(xb[i], 1)
        if wmax >= 2:
            for g in groups.values():
                if len(g) < 2:
                    continue
                cnt: Dict[int, int] = {}
                for i in g:
                    cnt[xb[i]] = cnt.get(xb[i], 0) + 1
                items = list(cnt.items())
                for a in range(len(items)):
                    xa, ca = items[a]
                    for b in range(a + 1, len(items)):
                        xb_, cb = items[b]
                        add(xa ^ xb_, 2, ca * cb)
        if wmax >= 3:
            pos = {i: k for k, i in enumerate(allowed)}
            L = len(allowed)
            for a in range(L):
                i = allowed[a]
                ri, yi = rn[i], xb[i]
                for b in range(a + 1, L):
                    j = allowed[b]
                    g = groups.get(ri ^ rn[j])
                    if not g:
                        continue
                    yij = yi ^ xb[j]
                    for k in g:
                        if pos[k] > b:
                            add(yij ^ xb[k], 3)
        if wmax >= 4 and w4:
            bk: Dict[int, list] = {}
            L = len(allowed)
            for a in range(L):
                i = allowed[a]
                for b in range(a + 1, L):
                    j = allowed[b]
                    bk.setdefault(rn[i] ^ rn[j], []).append((i, j, xb[i] ^ xb[j]))
            c4: Dict[int, int] = {}
            for lst in bk.values():
                nl = len(lst)
                for u in range(nl):
                    i, j, yu = lst[u]
                    for v in range(u + 1, nl):
                        k, l, yv = lst[v]
                        y = yu ^ yv
                        if y and k != i and k != j and l != i and l != j:
                            c4[y] = c4.get(y, 0) + 1
            for y, c in c4.items():
                add(y, 4, c // 3)
        del full
        return dict(x0=x0, h_spec=h_spec, h_chk=None, h_any=h_any, f=dimW - dimD, dimD=dimD, dimW=dimW,
                    rank_pat=None, wmax=wmax, w4=bool(w4 and wmax >= 4))

    def witnesses(self, st: dict, detectors: str = "checks+spectators", wmax: int = 3, limit: int = 256):
        """harmful undetected supports of weight <= min(wmax, 3) for both sides (W model: W-undetected, flipping a
        target; checks model: D-undetected, flipping a target at the representatives x0), lowest weights first, at most
        ``limit``; used as the focus of targeted moves (port of cp70_more/anneal_cp.py ``bad_list``)"""
        out = []
        wm = min(wmax, 3)
        for t in ("X", "Z"):
            x0, dimD, dimW, allowed, rc, rn, xb = self._residues(st, t)
            res = rc if detectors == "checks" else rn
            groups: Dict[int, list] = {}
            for i in allowed:
                groups.setdefault(res[i], []).append(i)
            found = [(i,) for i in groups.get(0, []) if xb[i]]
            for g in groups.values():
                for a in range(len(g)):
                    for b in range(a + 1, len(g)):
                        if xb[g[a]] ^ xb[g[b]]:
                            found.append((g[a], g[b]))
            if wm >= 3 and len(found) < limit:
                pos = {i: k for k, i in enumerate(allowed)}
                for a in range(len(allowed)):
                    i = allowed[a]
                    for b in range(a + 1, len(allowed)):
                        j = allowed[b]
                        for k in groups.get(res[i] ^ res[j], ()):
                            if pos[k] > b and xb[i] ^ xb[j] ^ xb[k]:
                                found.append((i, j, k))
                    if len(found) >= limit:
                        break
            out.extend(found)
        out.sort(key=len)
        return out[:limit]

    def evaluate(self, st: dict, W=(3.0, 1.0), w4: bool = True, fast_w: bool = False):
        """``fast_w``: W-model fast path (``side_w``; h_chk not computed)"""
        f = self.side_w if fast_w else self.side
        rx = f(st, "X", W, w4)
        rz = f(st, "Z", W, w4)
        c1 = sum(x is None for x in rx["x0"]) + sum(z is None for z in rz["x0"])
        if not c1:
            for j in range(self.m):
                for k in range(self.m):
                    if popcount(rx["x0"][j] & rz["x0"][k]) % 2 != (j == k):
                        c1 += 1
        return rx, rz, c1


def cost_of(rx, rz, c1, detectors: str = "checks+spectators", W=(3.0, 1.0), lam_z: float = 0.0) -> float:
    key = "h_chk" if detectors == "checks" else "h_spec"
    c = sum(W[w] * h[w] for r in (rx, rz) for h in r[key] for w in range(len(W)))
    return c + 500.0 * c1 + lam_z * rz["f"]


def harm_cost(rx, rz, c1, detectors: str = "checks+spectators", W=None) -> float:
    """cost without the spectator guidance term: 0 <=> solution in the chosen detector model.  ``W`` defaults to
    weight 1 for every counted weight (all of rx's weights count)"""
    if W is None:
        W = (1.0,) * rx["wmax"]
    return cost_of(rx, rz, c1, detectors, W, lam_z=0.0)
