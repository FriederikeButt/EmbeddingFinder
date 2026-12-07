"""Exact verification of an embedding, independent of any search.

Definitions:
  K_X   = {w : H_Z w = 0, R_X w = 0}                       X-type, commute with the Z checks, trivial outside
  F_X   = {w in K_X : w|S in Q_X}                          fixed group (detector-like operators + fixed spectators)
  D_X   = F_X ∩ rs H_X                                     detectors from host checks
  x_t   in K_X with x_t|S in L_{X,t} + Q_X                 target (C1); unique modulo F_X
  f_X   = dim F_X - dim D_X                                number of |+̄⟩ spectators; f_Z (mirror) = |0̄⟩ spectators
  Z side mirror (H_X, R_Z, Q_Z, L_Z).
Detector models for the Z side (X-type detectors catch Z errors on qubits outside |0⟩):
  "checks"              𝒟_X = D_X
  "checks+readouts"     𝒟_X = D_X + span(readouts_x)          (readouts must lie in F_X)
  "checks+spectators"   𝒟_X = F_X                             (W mode)
Escape distance per target t: esc_t = max over representatives x ∈ x_t + F_X of min{|e| : supp e ∩ O = ∅, 𝒟_X e = 0,
x·e = 1} (the representative only matters modulo F_X ∩ 𝒟_X, so in W mode there is one).  Joint escape = min_t esc_t
(an error is harmful if it flips any target).  Weight is per qubit (Bell / GHZ₃ preparation faults are weight ≤ 1
modulo block stabilizers).
Target escape distance d_t (``distance``; 2 <= d_t <= d_Q, d_t <= 5) decides ``ok``
(esc >= d_t); enumeration weight min(d_t - 1, 4) for the best-representative search; harm counts per weight up to
min(d_t, 4) at the chosen representatives.
"""
from __future__ import annotations

import itertools
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import gf2
from .embedding import Embedding

__all__ = ["VerificationReport", "verify", "Analysis", "min_weight", "enum_undetected", "harm_counts_by_weight",
           "target_representatives", "check_inner_action", "MODELS", "resolve_distance"]

MODELS = ("checks", "checks+readouts", "checks+spectators")


# ================================================================================================== exact helpers
def _xor_lit(lits, nv, cl):
    acc = lits[0]
    for b in lits[1:]:
        nv[0] += 1
        y = nv[0]
        cl.extend([[-y, acc, b], [-y, -acc, -b], [y, -acc, b], [y, acc, -b]])
        acc = y
    return acc


def min_weight(D, Lrows, allowed: Sequence[int], wmax: int = 8, solver: str = "cadical195"):
    """Exact min |e| with supp e ⊆ allowed, D e = 0 and Lrows e != 0 (some row odd), or (None, None) if > wmax.
    One incremental SAT model (Tseitin XORs + ITotalizer), bound increased 1, 2, ..."""
    from pysat.card import ITotalizer
    from pysat.solvers import Solver
    allowed = [int(q) for q in allowed]
    if not allowed:
        return None, None
    var = {q: k + 1 for k, q in enumerate(allowed)}
    nv = [len(allowed)]
    cl: List[List[int]] = []
    D = np.atleast_2d(np.asarray(D)) if np.size(D) else np.zeros((0, 0), np.uint8)
    for row in D:
        lits = [var[int(q)] for q in np.flatnonzero(row) if int(q) in var]
        if lits:
            cl.append([-_xor_lit(lits, nv, cl)])
    ors = []
    for row in np.atleast_2d(np.asarray(Lrows)):
        lits = [var[int(q)] for q in np.flatnonzero(row) if int(q) in var]
        if lits:
            ors.append(_xor_lit(lits, nv, cl))
    if not ors:
        return None, None
    cl.append(ors)
    ub = min(wmax, len(allowed))
    tot = ITotalizer(lits=list(range(1, len(allowed) + 1)), ubound=ub, top_id=nv[0])
    out = (None, None)
    with Solver(name=solver, bootstrap_with=cl + tot.cnf.clauses) as s:
        for w in range(1, ub + 1):
            ok = s.solve(assumptions=[-tot.rhs[w]] if w < len(allowed) else [])
            if ok:
                mset = set(l for l in s.get_model() if l > 0)
                wit = [q for q in allowed if var[q] in mset]
                out = (len(wit), wit)
                break
    tot.delete()
    return out


def _colint(M, q) -> int:
    """column q of M as an int (bit i = row i)"""
    col = np.flatnonzero(M[:, q]) if len(M) else []
    r = 0
    for i in col:
        r |= 1 << int(i)
    return r


def enum_undetected(D, allowed: Sequence[int], wmax: int = 3) -> List[Tuple[int, ...]]:
    """All nonzero e with |e| <= wmax (<= 4), supp e ⊆ allowed, D e = 0 (meet in the middle on syndromes: every such
    e is the disjoint union of two parts of size <= 2 with equal syndromes)."""
    if wmax > 4:
        raise ValueError("enum_undetected supports wmax <= 4")
    allowed = [int(q) for q in allowed]
    syn = {q: (_colint(D, q) if np.size(D) else 0) for q in allowed}
    half: Dict[int, List[Tuple[int, ...]]] = {0: [()]}
    for q in allowed:
        half.setdefault(syn[q], []).append((q,))
    if wmax >= 3:
        for a, b in itertools.combinations(allowed, 2):
            half.setdefault(syn[a] ^ syn[b], []).append((a, b))
    found = set()
    for s, lst in half.items():
        L = len(lst)
        for i in range(L):
            A = lst[i]
            for j in range(i, L):
                B = lst[j]
                if len(A) + len(B) > wmax or (A and B and set(A) & set(B)):
                    continue
                e = tuple(sorted(A + B))
                if e:
                    found.add(e)
    return sorted(found, key=lambda e: (len(e), e))


def harm_counts_by_weight(D, allowed: Sequence[int], targets, wmax: int) -> Dict[int, int]:
    """{w: number of distinct supports e with |e| = w <= wmax (<= 4), supp e ⊆ allowed, D e = 0 and x·e = 1 for SOME
    target row x} (counted per support, "any target")."""
    U = enum_undetected(D, allowed, wmax)
    xs = [gf2.toint(np.asarray(x)) for x in targets]
    out = {w: 0 for w in range(1, wmax + 1)}
    for e in U:
        if any(_dot_int(x, e) for x in xs):
            out[len(e)] += 1
    return out


def _dot_int(row_int: int, e: Sequence[int]) -> int:
    r = 0
    for q in e:
        r ^= (row_int >> q) & 1
    return r


# ================================================================================================== analysis
class Analysis:
    """All linear-algebra objects of an embedding (cached).  ``side`` 'X' = X-type operators (they catch Z errors)."""

    def __init__(self, emb: Embedding):
        self.emb = emb
        self.n = emb.n
        self.S = list(emb.S)
        self.QX, self.QZ, self.LX, self.LZ = emb.inner_matrices()
        self._c: dict = {}

    def mats(self, side: str):
        """(H_check, H_stab, Q, L, R): for side 'X': H_Z (commute with), H_X (stabilizers), Q_X, L_X, R_X"""
        h = self.emb.host
        if side == "X":
            return h.HZ, h.HX, self.QX, self.LX, self.emb.outside_rows("X")
        return h.HX, h.HZ, self.QZ, self.LZ, self.emb.outside_rows("Z")

    def K(self, side):
        """basis of {w : H_check w = 0, R w = 0} (canonical: nullspace of the stacked matrix)"""
        key = ("K", side)
        if key not in self._c:
            Hc, _, _, _, R = self.mats(side)
            self._c[key] = gf2.nullspace(np.vstack([Hc, R]) if len(R) else Hc)
        return self._c[key]

    def Qperp(self, side):
        key = ("Qp", side)
        if key not in self._c:
            Q = self.mats(side)[2]
            self._c[key] = gf2.nullspace(Q) if Q.any() else np.eye(len(self.S), dtype=np.uint8)
        return self._c[key]

    def M(self, side):
        key = ("M", side)
        if key not in self._c:
            K = self.K(side)
            self._c[key] = ((K[:, self.S].astype(np.int64) @ self.Qperp(side).T.astype(np.int64)) % 2).astype(np.uint8)
        return self._c[key]

    def F(self, side):
        """fixed group F (RREF basis)"""
        key = ("F", side)
        if key not in self._c:
            K, M = self.K(side), self.M(side)
            Gc = gf2.nullspace(M.T) if M.size else np.eye(len(K), dtype=np.uint8)
            G = (Gc.astype(np.int64) @ K.astype(np.int64)) % 2 if len(Gc) else np.zeros((0, self.n), np.int64)
            self._c[key] = gf2.span_basis(G.astype(np.uint8), self.n)
        return self._c[key]

    def D(self, side):
        """detectors from host checks: F ∩ rs H_stab (RREF basis)"""
        key = ("D", side)
        if key not in self._c:
            _, Hs, _, _, R = self.mats(side)
            cons = [(Hs.astype(np.int64) @ R.T.astype(np.int64)) % 2] if len(R) else []
            cons.append((Hs[:, self.S].astype(np.int64) @ self.Qperp(side).T.astype(np.int64)) % 2)
            C = np.hstack(cons).astype(np.uint8)
            coef = gf2.nullspace(C.T) if C.size else np.eye(len(Hs), dtype=np.uint8)
            if len(coef):
                Dm = gf2.span_basis(((coef.astype(np.int64) @ Hs.astype(np.int64)) % 2).astype(np.uint8), self.n)
            else:
                Dm = np.zeros((0, self.n), np.uint8)
            self._c[key] = Dm
        return self._c[key]

    def base_target(self, side, t) -> Optional[np.ndarray]:
        """x_t⁰ (side 'X') or z_t⁰: one solution of C1 (canonical), or None"""
        key = ("x0", side, t)
        if key not in self._c:
            K, M = self.K(side), self.M(side)
            L = self.mats(side)[3]
            b = (L[t].astype(np.int64) @ self.Qperp(side).T.astype(np.int64)) % 2
            a = gf2.solve_affine(M.T, b) if M.size else np.zeros(len(K), np.uint8)
            if a is None:
                self._c[key] = None
            else:
                self._c[key] = ((a.astype(np.int64) @ K.astype(np.int64)) % 2).astype(np.uint8)
        return self._c[key]

    def detector_rows(self, side, model):
        """𝒟 for a detector model (rows, RREF basis)"""
        key = ("det", side, model)
        if key not in self._c:
            if model == "checks":
                Dm = self.D(side)
            elif model == "checks+spectators":
                Dm = self.F(side)
            elif model == "checks+readouts":
                Rm = self.emb.readout_matrix(side)
                Dm = gf2.span_basis(np.vstack([self.D(side), Rm]), self.n) if len(Rm) else self.D(side)
            else:
                raise ValueError("unknown detector model %r" % model)
            self._c[key] = Dm
        return self._c[key]

    def rep_freedom(self, side, model):
        """basis V of F modulo (F ∩ 𝒟): representatives of a target are x⁰ + span V"""
        key = ("V", side, model)
        if key not in self._c:
            F, Dm = self.F(side), self.detector_rows(side, model)
            Fi = gf2.intersect(F, Dm, self.n)
            self._c[key] = gf2.complement_basis(Fi, F, self.n)
        return self._c[key]

    def allowed(self, side):
        """qubits on which the errors caught by this side can act: Z errors (side 'X') not on |0⟩, X errors not on |+⟩"""
        bad = set(self.emb.zero if side == "X" else self.emb.plus)
        return [q for q in range(self.n) if q not in bad]

    def readouts_valid(self, side) -> bool:
        Rm = self.emb.readout_matrix(side)
        F = self.F(side)
        return all(gf2.in_span(r, F) for r in Rm)


# ================================================================================================== escape
def _escape_side(A: Analysis, side: str, model: str, wmax: int, wenum: int = 3, max_sat_reps: int = 256):
    """Per-target escape (best representative), joint escape, witnesses.  Exact; returns dict."""
    m = A.emb.m
    Dm = A.detector_rows(side, model)
    V = A.rep_freedom(side, model)
    allowed = A.allowed(side)
    x0 = [A.base_target(side, t) for t in range(m)]
    if any(v is None for v in x0):
        return dict(per_target=[None] * m, joint=None, exact=False, note="C1 fails: no target", reps=None)
    per, wit, reps, exact = [], [], [], True
    if len(V) == 0:
        for t in range(m):
            w, e = min_weight(Dm, x0[t], allowed, wmax)
            per.append(w)
            wit.append(e)
            reps.append(x0[t])
    else:
        U = enum_undetected(Dm, allowed, wenum)
        Vint = [gf2.toint(v) for v in V]
        nV = len(V)
        for t in range(m):
            xi = gf2.toint(x0[t])
            sigs = {}
            for e in U:
                b0 = _dot_int(xi, e)
                bv = 0
                for j, vi in enumerate(Vint):
                    bv |= _dot_int(vi, e) << j
                key = (len(e), b0, bv)
                if key not in sigs:
                    sigs[key] = e
            order = sorted(sigs)
            esc_c = {}
            for c in range(1 << nV):
                best = None
                for (w, b0, bv) in order:
                    if b0 ^ (gf2.popcount(c & bv) & 1):
                        best = (w, sigs[(w, b0, bv)])
                        break
                esc_c[c] = best
            above = [c for c in range(1 << nV) if esc_c[c] is None]
            if above:
                # some representatives have no harmful undetected error of weight <= wenum: exact value by SAT
                cand = above[:max_sat_reps]
                if len(above) > max_sat_reps:
                    exact = False
                vals = []
                for c in cand:
                    rep = x0[t].copy()
                    for j in range(nV):
                        if c >> j & 1:
                            rep ^= V[j]
                    w, e = min_weight(Dm, rep, allowed, wmax)
                    vals.append(((w if w is not None else wmax + 1), c, e))
                wbest, cbest, ebest = max(vals, key=lambda z: (z[0], -z[1]))
                per.append(None if wbest > wmax else wbest)
                wit.append(ebest)
            else:
                cbest = max(range(1 << nV), key=lambda c: (esc_c[c][0], -c))
                per.append(esc_c[cbest][0])
                wit.append(list(esc_c[cbest][1]))
            rep = x0[t].copy()
            for j in range(nV):
                if cbest >> j & 1:
                    rep ^= V[j]
            reps.append(rep)
    finite = [w for w in per if w is not None]
    joint = min(finite) if len(finite) == len(per) else (min(finite) if finite else None)
    tj = per.index(joint) if joint is not None else None
    return dict(per_target=per, joint=joint, witness=wit[tj] if tj is not None else None, exact=exact,
                reps=[np.flatnonzero(r).tolist() for r in reps], rep_dim=len(V))


# ================================================================================================== inner check (C2)
def _pauli(n, x=None, z=None):
    import stim
    x = np.zeros(n, np.uint8) if x is None else np.asarray(x)
    z = np.zeros(n, np.uint8) if z is None else np.asarray(z)
    return stim.PauliString("".join("_XZY"[int(x[i]) + 2 * int(z[i])] for i in range(n)))


def _xz(P, n):
    x = np.array([1 if P[i] in (1, 2) else 0 for i in range(n)], np.uint8)
    z = np.array([1 if P[i] in (2, 3) else 0 for i in range(n)], np.uint8)
    return x, z


def _group_element(QX, QZ, x, z, n):
    """the stabilizer-group element with X part x, Z part z (generators with sign +), as a stim PauliString, or None"""
    if not (gf2.in_span(x, QX) if QX.any() else not x.any()) or not (gf2.in_span(z, QZ) if QZ.any() else not z.any()):
        return None
    return _pauli(n, x=x) * _pauli(n, z=z)


def check_inner_action(inner) -> dict:
    """C2 for one copy (A = S), exact.
    transversal_HXY: stim tableau of H_XY on all positions (followed by Z on the positions with pattern a_p = 1, i.e. the
                     conjugate gate there): every stabilizer generator -> +(stabilizer element), X̄ -> ±Ȳ-class,
                     Z̄ -> ±Z̄ (reported with signs; Steane: X̄ -> -Y^7·..., see report).
    transversal_T:   |g| ≡ 0 (mod 8) for every X-stabilizer g, and |g + x̄| ≡ c (mod 8) constant with c odd: T^n is the
                     logical diag(1, ω^c) (c = 7: T̄†), exact on the code space.
    fold_HXY:        U = S on fixed points of the fold, CZ on mirrored pairs: U preserves the stabilizer group (unsigned)
                     and maps X̄ -> Ȳ-class, Z̄ -> Z̄-class; a Pauli frame P with P·U fixing all signs (X̄ -> +X̄Z̄ product,
                     Z̄ -> -Z̄, stabilizers +) is computed.  The GHZ(5) measurement ancilla is circuit-level, not checked.
    """
    kind = inner.check.kind
    n = inner.n
    QX, QZ, LX, LZ = inner.QX, inner.QZ, inner.LX[0], inner.LZ[0]
    if kind == "none" or not inner.check.verifiable:
        return dict(kind=kind, verified=False, ok=None, note="no verifiable check declared")
    if kind == "transversal_T":
        els = list(gf2.span_elements(gf2.span_basis(QX)))
        w0 = sorted({int(g.sum()) % 8 for g in els})
        w1 = sorted({int((g ^ LX).sum()) % 8 for g in els})
        ok = w0 == [0] and len(w1) == 1 and w1[0] % 2 == 1
        act = {1: "T", 3: "T^3", 5: "T^5", 7: "T^dagger"}.get(w1[0]) if len(w1) == 1 else None
        return dict(kind=kind, verified=True, ok=bool(ok), stabilizer_weights_mod8=w0, logical_weights_mod8=w1,
                    logical_action=act)
    import stim
    c = stim.Circuit()
    if kind == "transversal_HXY":
        c.append("H_XY", list(range(n)))
        pat = inner.check.pattern
        if pat:
            if len(pat) != n:
                return dict(kind=kind, verified=True, ok=False, note="pattern length != n")
            conj = [p for p in range(n) if pat[p]]
            if conj:
                c.append("Z", conj)          # conjugate variant on these positions: X -> -Y, Z -> -Z
    elif kind == "fold_HXY":
        f = inner.check.fold
        if f is None or sorted(f) != list(range(n)) or any(f[f[p]] != p for p in range(n)):
            return dict(kind=kind, verified=True, ok=False, note="fold is not an involution")
        fixed = [p for p in range(n) if f[p] == p]
        if fixed:
            c.append("S", fixed)
        for p in range(n):
            if f[p] > p:
                c.append("CZ", [p, f[p]])
    else:
        return dict(kind=kind, verified=False, ok=None, note="unknown check kind")
    T = stim.Tableau.from_circuit(c)
    gens = [("X", r) for r in QX] + [("Z", r) for r in QZ]
    stab_ok, stab_signs = True, []
    for typ, r in gens:
        P = _pauli(n, x=r) if typ == "X" else _pauli(n, z=r)
        Q = T(P)
        x, z = _xz(Q, n)
        g = _group_element(QX, QZ, x, z, n)
        if g is None:
            stab_ok = False
            stab_signs.append(None)
            continue
        same = g == Q
        neg = g == -Q
        stab_signs.append(1 if same else (-1 if neg else 0))
    imgX, imgZ = T(_pauli(n, x=LX)), T(_pauli(n, z=LZ))
    xX, zX = _xz(imgX, n)
    xZ, zZ = _xz(imgZ, n)
    # X̄ -> Ȳ class: X part in L_X + Q_X and Z part in L_Z + Q_Z;  Z̄ -> Z̄ class: X part in Q_X, Z part in L_Z + Q_Z
    inQ = lambda v, Q, L: gf2.in_span(v ^ L, Q) if Q.any() else not (v ^ L).any()
    inS = lambda v, Q: gf2.in_span(v, Q) if Q.any() else not v.any()
    x_to_y = inQ(xX, QX, LX) and inQ(zX, QZ, LZ)
    z_to_z = inS(xZ, QX) and inQ(zZ, QZ, LZ)
    res = dict(kind=kind, verified=True, stabilizers_preserved=bool(stab_ok), stabilizer_signs=stab_signs,
               X_image=str(imgX), Z_image=str(imgZ), X_to_Y_class=bool(x_to_y), Z_to_Z_class=bool(z_to_z))
    if kind == "transversal_HXY":
        res["ok"] = bool(stab_ok and all(s == 1 for s in stab_signs) and x_to_y and z_to_z)
    else:
        # Pauli frame: P·U flips the sign of every image that anticommutes with P.  Solve for P = X(a) Z(b) such that
        # all stabilizer signs become +, X̄ image sign as is, Z̄ image -> -Z̄-class sign (H_XY convention).
        res["ok"] = bool(stab_ok and all(s in (1, -1) for s in stab_signs) and x_to_y and z_to_z)
        if res["ok"]:
            imgs = [T(_pauli(n, x=r) if typ == "X" else _pauli(n, z=r)) for typ, r in gens]
            rows, rhs = [], []
            for Q, s in zip(imgs, stab_signs):
                x, z = _xz(Q, n)
                rows.append(np.concatenate([z, x]))          # P = X(a)Z(b) anticommutes with Q iff a·z + b·x = 1
                rhs.append(0 if s == 1 else 1)
            # Z̄ image: want sign such that image = -(group element with that X/Z part) up to the stabilizer factor
            gZ = _pauli(n, x=xZ) * _pauli(n, z=zZ)
            sZ = 1 if gZ == imgZ else -1
            rows.append(np.concatenate([zZ, xZ]))
            rhs.append(0 if sZ == -1 else 1)
            sol = gf2.solve_affine(np.array(rows, np.uint8), np.array(rhs, np.uint8))
            res["pauli_frame"] = None if sol is None else {"X": np.flatnonzero(sol[:n]).tolist(),
                                                            "Z": np.flatnonzero(sol[n:]).tolist()}
            res["ok"] = sol is not None
    return res


# ================================================================================================== representatives
_POP = np.array([bin(i).count("1") for i in range(256)], np.int64)


def _min_reps(v0, G, S, limit=26, seed=1):
    """vectors of v0 + span(G) minimising (weight on S, total weight); exhaustive meet in the middle if dim G <= limit,
    else greedy with restarts (flagged)."""
    n = len(v0)
    G = gf2.span_basis(G, n) if len(G) else np.zeros((0, n), np.uint8)
    g = len(G)
    mask = np.zeros(n, np.uint8)
    mask[list(S)] = 1
    key = lambda v: 1000 * int((v & mask).sum()) + int(v.sum())
    if g <= limit:
        h = g // 2

        def table(rows):
            k = len(rows)
            c = ((np.arange(2 ** k)[:, None] >> np.arange(k)) & 1).astype(np.int64)
            V = (c @ rows.astype(np.int64)) % 2 if k else np.zeros((1, n), np.int64)
            return np.packbits(V.astype(np.uint8), axis=1)
        A = table(G[:h]) ^ np.packbits(v0)[None, :]
        B = table(G[h:])
        pm = np.packbits(mask)
        best, out = None, []
        for a0 in range(0, len(A), 256):
            X = A[a0:a0 + 256, None, :] ^ B[None, :, :]
            K = 1000 * _POP[X & pm].sum(-1) + _POP[X].sum(-1)
            kmin = K.min()
            if best is None or kmin < best:
                best, out = kmin, []
            if kmin == best:
                ia, ib = np.nonzero(K == kmin)
                out += [np.unpackbits(X[i, j])[:n] for i, j in zip(ia, ib)]
        return out, dict(exhaustive=True, dim=g)
    rng = np.random.default_rng(seed)
    best, out = None, []
    for _ in range(300):
        v = v0 ^ (rng.integers(0, 2, g).astype(np.int64) @ G.astype(np.int64) % 2).astype(np.uint8)
        improved = True
        while improved:
            improved = False
            for r in list(G) + [G[a] ^ G[b] for a in range(g) for b in range(a + 1, g)]:
                w = v ^ r
                if key(w) < key(v):
                    v, improved = w, True
        if best is None or key(v) < best:
            best, out = key(v), [v]
        elif key(v) == best and not any((v == o).all() for o in out):
            out.append(v)
    return out, dict(exhaustive=False, dim=g)


def target_representatives(emb: Embedding, rule: str = "fewest_code_then_weight", analysis: Optional[Analysis] = None):
    """(xs, zs, info): per copy one X̄ and one Z̄ (host-qubit lists), chosen among all extensions x_t + F_X by
    (fewest code qubits, then lowest weight); the pair with the smallest overlap and x·z = 1 is taken."""
    if rule != "fewest_code_then_weight":
        raise ValueError("unknown rule %r" % rule)
    A = analysis or Analysis(emb)
    S = A.S
    reps, info = {}, {}
    for side in ("X", "Z"):
        reps[side] = []
        for t in range(emb.m):
            v0 = A.base_target(side, t)
            if v0 is None:
                raise ValueError("C1 fails for copy %d (%s side)" % (t + 1, side))
            mins, inf = _min_reps(v0, A.F(side), S)
            reps[side].append(mins)
            info[side] = inf
    xs, zs = [], []
    for t in range(emb.m):
        best = min((int((x & z).sum()), i, j) for i, x in enumerate(reps["X"][t]) for j, z in enumerate(reps["Z"][t])
                   if int(x.astype(np.int64) @ z) % 2 == 1)
        xs.append(np.flatnonzero(reps["X"][t][best[1]]).tolist())
        zs.append(np.flatnonzero(reps["Z"][t][best[2]]).tolist())
    return xs, zs, info


# ================================================================================================== stim cross-check
def _mpp_targets(P):
    import stim
    out, first = [], True
    for i in range(len(P)):
        b = P[i]
        if b == 0:
            continue
        if not first:
            out.append(stim.target_combiner())
        first = False
        out.append({1: stim.target_x, 2: stim.target_y, 3: stim.target_z}[b](i))
    return out


def _dem_errors(circuit):
    dem = circuit.detector_error_model(decompose_errors=False, approximate_disjoint_errors=True,
                                       allow_gauge_detectors=False)
    errs = []
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        dets = frozenset(t.val for t in inst.targets_copy() if t.is_relative_detector_id())
        obs = 0
        for t in inst.targets_copy():
            if t.is_logical_observable_id():
                obs ^= 1 << t.val
        errs.append((dets, obs))
    return errs


def fault_distance(circuit, max_w: int = 3) -> Optional[int]:
    """exhaustive DEM fault distance <= max_w (<= 3), None if > max_w"""
    errs = _dem_errors(circuit)
    if any(not d and o for d, o in errs):
        return 1
    by: Dict[frozenset, set] = {}
    for d, o in errs:
        by.setdefault(d, set()).add(o)
    if any(len(s) > 1 for s in by.values()):
        return 2
    if max_w < 3:
        return None
    keys = list(by)
    for a in range(len(keys)):
        for b in range(a + 1, len(keys)):
            Dd = keys[a] ^ keys[b]
            if Dd in by:
                for o1 in by[keys[a]]:
                    for o2 in by[keys[b]]:
                        for o3 in by[Dd]:
                            if o1 ^ o2 ^ o3:
                                return 3
    return None


def _escape_circuit(A: Analysis, basis: str, Ls, extra_det_rows, p_err=1e-3, noisy_prep=True):
    """stim144.py escape_circuit: noiseless S-state preparation (Q stabilizers + all target logicals in ``basis``),
    outside blocks by explicit noisy circuits, DEPOLARIZE1 on every qubit, one noiseless MPP round of all host checks,
    detectors D_X, D_Z (+ extra MPP detectors: fixed spectator logicals for W mode), observables Ls."""
    import stim
    emb = A.emb
    n = A.n
    h = emb.host
    S = A.S
    QXq, QZq = emb.lift(A.QX), emb.lift(A.QZ)
    Lq = emb.lift(A.LX if basis == "X" else A.LZ)
    st = [_pauli(n, x=r) for r in QXq if r.any()] + [_pauli(n, z=r) for r in QZq if r.any()]
    st += [_pauli(n, x=r) if basis == "X" else _pauli(n, z=r) for r in Lq]
    Sset = set(S)
    I = np.eye(n, dtype=np.uint8)
    st += [_pauli(n, z=I[i]) for i in range(n) if i not in Sset]
    c = stim.Tableau.from_stabilizers(st, allow_redundant=True, allow_underconstrained=False).to_circuit(
        method="elimination")

    def R(g, qs):
        c.append(g, qs)
        if noisy_prep:
            c.append("DEPOLARIZE1", qs, p_err)

    def CX(a, b):
        c.append("CX", [a, b])
        if noisy_prep:
            c.append("DEPOLARIZE2", [a, b], p_err)
    if emb.zero:
        R("R", list(emb.zero))
    if emb.plus:
        R("RX", list(emb.plus))
    for a, b in emb.bell:
        R("RX", [a]); R("R", [b]); CX(a, b)
    for a, b, d in emb.ghz_z:
        R("RX", [a]); R("R", [b, d]); CX(a, b); CX(a, d)
    for a, b, d in emb.ghz_x:
        R("R", [a]); R("RX", [b, d]); CX(b, a); CX(d, a)
    c.append("DEPOLARIZE1", range(n), p_err)
    checks = [_pauli(n, x=r) for r in h.HX] + [_pauli(n, z=r) for r in h.HZ]
    for P in checks:
        c.append("MPP", _mpp_targets(P))
    M = len(checks)
    for side, off, H in (("X", 0, h.HX), ("Z", len(h.HX), h.HZ)):
        for v in A.D(side):
            coef = gf2.solve_coef(H, v)
            assert coef is not None
            c.append("DETECTOR", [stim.target_rec(off + int(j) - M) for j in np.flatnonzero(coef)])
    for side, rows in extra_det_rows:
        for r in rows:
            c.append("MPP", _mpp_targets(_pauli(n, x=r) if side == "X" else _pauli(n, z=r)))
            c.append("DETECTOR", [stim.target_rec(-1)])
    for k, L in enumerate(Ls):
        v = np.zeros(n, np.uint8)
        v[list(L)] = 1
        c.append("MPP", _mpp_targets(_pauli(n, x=v) if basis == "X" else _pauli(n, z=v)))
        c.append("OBSERVABLE_INCLUDE", [stim.target_rec(-1)], k)
    return c


def _stim_crosscheck(A: Analysis, escape: dict) -> dict:
    out = {}
    for model in ("checks", "checks+spectators"):
        res = {}
        for basis, side, key in (("X", "X", "esc_Z"), ("Z", "Z", "esc_X")):
            # basis X: X-type observables (targets x_t), flipped by Z errors, caught by X detectors (side X)
            info = escape[model]["detail"][side]
            Ls = info["reps"]
            extra = [(side, A.rep_freedom(side, "checks"))] if model == "checks+spectators" else []
            # spectator MPPs of the other side are irrelevant for this basis' observables but harmless; include only
            # this side's fixed spectator logicals (they are deterministic in this preparation basis).
            c_noisy = _escape_circuit(A, basis, Ls, extra, noisy_prep=True)
            c_ideal = _escape_circuit(A, basis, Ls, extra, noisy_prep=False)
            det = not c_noisy.without_noise().compile_detector_sampler().sample(4, append_observables=True).any()
            fdn, fdi = fault_distance(c_noisy, 3), fault_distance(c_ideal, 3)
            q = info["joint"]
            exp = q if (q is not None and q <= 3) else None
            res[basis] = dict(deterministic=bool(det), fd_noisy_prep=fdn, fd_ideal_prep=fdi, expected=exp,
                              ok=bool(det and fdn == exp and fdi == exp))
        res["ok"] = all(res[b]["ok"] for b in ("X", "Z"))
        out[model] = res
    out["ok"] = all(out[m]["ok"] for m in ("checks", "checks+spectators"))
    return out


# ================================================================================================== report
@dataclass
class VerificationReport:
    """Result of :func:`verify`. All numbers are exact unless a note says otherwise.

    Attributes
    ----------
    ok : bool
        True if every check below passes and the escape distance in the chosen model ``model`` is ≥ ``distance``.
    partition_ok : bool
        Every host qubit has exactly one role.
    c1 : dict
        Target logicals: for every copy t, host logicals X̄_t, Z̄_t exist that act as the inner X̄, Z̄ on the copy's
        code qubits, act trivially on the outside state, pair as X̄_t·Z̄_u = δ_tu and are not stabilizers
        (keys ``x_exists``, ``z_exists``, ``pairing_delta``, ``not_stabilizer``, ``ok``).
    c2 : dict
        The inner code's fault-tolerant check (e.g. transversal H_XY) acts as intended, where verifiable.
    c3_strict : bool or None
        Only for inner codes that need it (``full_lift``): every operator on the code qubits that commutes with the
        host checks also commutes with the inner stabilizers. None if not applicable.
    dims : dict
        Dimensions of the detector and fixed groups, and consistency flags.
    escape : dict
        ``{model: (esc_Z, esc_X)}`` for each detector model: the escape distance for Z errors and for X errors.
        ``None`` means larger than ``wmax``.
    escape_per_target : list of (int, int)
        The same per copy, in the chosen model.
    witnesses : dict
        Per model, a minimum-weight undetected error that flips a target, and the chosen target representatives.
    spectators : dict
        ``f_X`` (spectators fixed in |+̄⟩), ``f_Z`` (in |0̄⟩), ``other`` (host logicals left free), ``k_host``,
        ``targets`` and ``spectator_escape`` (per model: the spectator escape distances and ``S2_ok``).
    identities : dict
        Exact counting identities (sum rule f_X + f_Z = k − m and the detector identity), as a consistency check.
    stim_crosscheck : dict or None
        Result of the independent stim check (only with ``stim_check=True``).
    notes : list of str
        Remarks, e.g. where a value is a lower bound.
    model : str
        The detector model that decides ``ok``.
    seconds : float
        Wall time of the verification.
    distance : int
        Required escape distance d_t used for ``ok``.
    inner_distance : int
        d_Q = min(d_X, d_Z) of the inner code.
    harm_counts : dict
        ``{model: {"Z_errors"|"X_errors": {w: count}}}``: number of distinct undetected errors of weight w ≤ min(d_t, 4)
        that flip some target.
    """
    ok: bool
    partition_ok: bool
    c1: dict
    c2: dict
    c3_strict: Optional[bool]
    dims: dict
    escape: Dict[str, Tuple[Optional[int], Optional[int]]]
    escape_per_target: List[Tuple[Optional[int], Optional[int]]]
    witnesses: dict
    spectators: dict
    identities: dict
    stim_crosscheck: Optional[dict]
    notes: List[str] = field(default_factory=list)
    model: str = "checks+spectators"
    seconds: float = 0.0
    distance: int = 3                  # d_t used for ``ok``
    inner_distance: int = 3            # d_Q = min(d_X, d_Z) of the inner code
    harm_counts: dict = field(default_factory=dict)   # {model: {"Z_errors"|"X_errors": {w: count}}}, w <= min(d_t, 4)

    def to_dict(self) -> dict:
        """JSON-able dict of all fields"""
        d = asdict(self)
        d["escape"] = {k: list(v) for k, v in self.escape.items()}
        d["escape_per_target"] = [list(v) for v in self.escape_per_target]
        return d


def resolve_distance(emb: Embedding, distance: Optional[int] = None) -> int:
    """d_t: ``distance``, else the embedding's claimed distance, else d_Q.  2 <= d_t <= d_Q and d_t <= 5, else
    ValueError."""
    dQ = int(emb.inner.d)
    dt = distance if distance is not None else (emb.distance if getattr(emb, "distance", None) else dQ)
    dt = int(dt)
    if not (2 <= dt <= dQ and dt <= 5):
        raise ValueError("target distance d_t = %d not allowed: need 2 <= d_t <= d_Q = %d and d_t <= 5" % (dt, dQ))
    return dt


def verify(emb: Embedding, *, distance: Optional[int] = None, detectors: Optional[str] = None, wmax: int = 8,
           stim_check: bool = False, spec_wmax: int = 8, count_weights: bool = True) -> VerificationReport:
    """Check an embedding exactly, from scratch. Nothing stored in the embedding is trusted.

    Checks: (1) every host qubit has one role; (2) the inner code is consistent; (3) target logicals exist for every
    copy (C1); (4) the inner fault-tolerant check acts as intended (C2, where verifiable); (5) the escape distance
    in each detector model; (6) the spectators and two counting identities.

    The escape distance is computed at code level: a Pauli error on the host qubits, followed by one ideal round of
    host-check measurements (plus the fixed spectator logicals in the model "checks+spectators"). It is the minimum
    weight of an error that is undetected and flips a target logical, maximised over the target representatives.
    Z errors on |0⟩ and X errors on |+⟩ do nothing and are not counted. Circuits, hook errors and measurement
    errors are not part of this model.

    Parameters
    ----------
    emb : Embedding
    distance : int, optional
        Required escape distance d_t (2 ≤ d_t ≤ d_Q, d_t ≤ 5). Default: the distance the embedding claims, else
        the inner distance d_Q.
    detectors : {"checks+spectators", "checks", "checks+readouts"}, optional
        The model that decides ``ok``; all three are reported. Default: the embedding's claim, else
        ``"checks+spectators"``.
    wmax : int, default 8
        Largest error weight searched; larger escape distances are reported as ``None``.
    stim_check : bool, default False
        Also build the escape-round circuit in stim and compare its fault distance (needs stim).
    spec_wmax : int, default 8
        Largest weight searched for the spectator escape distances.
    count_weights : bool, default True
        Also count harmful errors per weight in every model (``harm_counts``).

    Returns
    -------
    VerificationReport

    Examples
    --------
    >>> rep = verify(emb)                    # emb: e.g. a Steane code found in q54
    >>> rep.ok, rep.escape["checks+spectators"], rep.spectators["f_X"], rep.spectators["f_Z"]
    (True, (3, 3), 4, 1)
    """
    t0 = time.time()
    model = detectors or getattr(emb, "detectors", None) or "checks+spectators"
    if model not in MODELS:
        raise ValueError("unknown detector model %r" % model)
    dt = resolve_distance(emb, distance)
    wenum = max(min(dt - 1, 4), 3)      # min(d_t - 1, 4), never below 3 (same values, less SAT)
    whc = min(dt, 4)
    notes: List[str] = []
    A = Analysis(emb)
    h, inner, m, n = emb.host, emb.inner, emb.m, emb.n
    S = A.S
    # (1) partition: validated by the Embedding constructor; re-checked here
    allq = list(S) + list(emb.zero) + list(emb.plus) + [q for p in emb.bell for q in p] + \
        [q for t in emb.ghz_x + emb.ghz_z for q in t]
    partition_ok = sorted(allq) == list(range(n))
    # (2) inner code consistency (Q^m)
    mul = lambda X, Y: (X.astype(np.int64) @ Y.T.astype(np.int64)) % 2
    inner_ok = (not mul(A.QX, A.QZ).any() and not mul(A.QX, A.LZ).any() and not mul(A.QZ, A.LX).any()
                and np.array_equal(mul(A.LX, A.LZ), np.eye(m, dtype=np.int64)))
    # (3) C1
    x0 = [A.base_target("X", t) for t in range(m)]
    z0 = [A.base_target("Z", t) for t in range(m)]
    exists = all(v is not None for v in x0 + z0)
    c1 = dict(inner_consistent=bool(inner_ok), x_exists=[v is not None for v in x0], z_exists=[v is not None for v in z0])
    if exists:
        G = np.array([[int(x0[t].astype(np.int64) @ z0[u]) % 2 for u in range(m)] for t in range(m)])
        c1["pairing_delta"] = bool(np.array_equal(G, np.eye(m, dtype=G.dtype)))
        c1["not_stabilizer"] = bool(all(not gf2.in_span(x0[t], h.HX) and not gf2.in_span(z0[t], h.HZ)
                                        for t in range(m)))
    else:
        c1["pairing_delta"] = c1["not_stabilizer"] = False
    st = emb.meta.get("stored_targets")
    if st:
        c1["stored_targets"] = emb.check_targets(st["x"], st["z"])["ok"]
    c1_ok = bool(inner_ok and exists and c1["pairing_delta"] and c1["not_stabilizer"])
    c1["ok"] = c1_ok
    # (4) detectors, fixed groups, dims, preservation
    dims = {}
    for side in ("X", "Z"):
        D, F = A.D(side), A.F(side)
        Q = A.QX if side == "X" else A.QZ
        DS = D[:, S] if len(D) else np.zeros((0, len(S)), np.uint8)
        dims["dim_D" + side] = len(D)
        dims["dim_F" + side] = len(F)
        dims["dim_D%s_S" % side] = gf2.rank(DS) if len(DS) else 0
        dims["dim_D%s_copy" % side] = [gf2.rank(D[:, list(emb.copies[c])]) if len(D) else 0 for c in range(m)]
        dims["gen_ok_" + side] = [bool(len(DS) and gf2.in_span(q, DS)) for q in Q]
        dims["preserved_" + side] = dims["dim_D%s_S" % side]
        dims["stab_rank_" + side] = gf2.rank(Q)
    # (5) escape distances, all models
    escape, detail = {}, {}
    if exists:
        for mod in MODELS:
            dZ = _escape_side(A, "X", mod, wmax, wenum=wenum)   # Z errors, X-type detectors
            dX = _escape_side(A, "Z", mod, wmax, wenum=wenum)   # X errors, Z-type detectors
            escape[mod] = (dZ["joint"], dX["joint"])
            detail[mod] = dict(X=dZ, Z=dX)
            if not (dZ["exact"] and dX["exact"]):
                notes.append("%s: best representative searched over at most 256 SAT candidates (lower bound)" % mod)
        if not emb.readouts_x and not emb.readouts_z:
            notes.append("no readouts: model 'checks+readouts' equals 'checks'")
        for side in ("X", "Z"):
            if not A.readouts_valid(side):
                notes.append("readouts_%s not all in the fixed group F_%s (not deterministic)" % (side.lower(), side))
        dZ, dX = detail[model]["X"], detail[model]["Z"]
        escape_per_target = [(dZ["per_target"][t], dX["per_target"][t]) for t in range(m)]
        # harm counts per weight at the chosen representatives (rep-independent in W), and the cross-check of the SAT
        # escape value by enumeration in the W model (weight min(d_t, 4) >= 3)
        hc = {}
        wcheck = max(whc, 3)
        for mod in MODELS:
            if not count_weights and mod != "checks+spectators":
                continue
            hm = {}
            for side, key in (("X", "Z_errors"), ("Z", "X_errors")):
                Dm = A.detector_rows(side, mod)
                reps = []
                for sup in detail[mod][side]["reps"]:
                    v = np.zeros(n, np.uint8)
                    v[sup] = 1
                    reps.append(v)
                ww = wcheck if mod == "checks+spectators" else whc
                hm[key] = harm_counts_by_weight(Dm, A.allowed(side), reps, ww)
            hc[mod] = hm
        for side, key, hk in (("X", "esc_Z", "Z_errors"), ("Z", "esc_X", "X_errors")):
            cnt = hc["checks+spectators"][hk]
            harm_ws = [w for w in sorted(cnt) if cnt[w] > 0]
            q = detail["checks+spectators"][side]["joint"]
            consistent = ((q is None or q > wcheck) == (not harm_ws)) and (not harm_ws or harm_ws[0] == q)
            dims["enum_consistent_" + key] = bool(consistent)
        if count_weights:
            harm_counts = {mod: {k: {w: c for w, c in v.items() if w <= whc} for k, v in hm.items()}
                           for mod, hm in hc.items()}
        else:
            harm_counts = {}
    else:
        escape_per_target = []
        harm_counts = {}
    witnesses = {mod: dict(Z_errors=detail[mod]["X"]["witness"], X_errors=detail[mod]["Z"]["witness"],
                           reps_x=detail[mod]["X"]["reps"], reps_z=detail[mod]["Z"]["reps"])
                 for mod in detail}
    # (6) spectators, identities
    k = h.k
    fX = dims["dim_FX"] - dims["dim_DX"]
    fZ = dims["dim_FZ"] - dims["dim_DZ"]
    spectators = dict(k_host=k, targets=m, f_X=int(fX), f_Z=int(fZ), other=int(k - m - fX - fZ),
                      needs_sign_readout=bool(fZ > 0))
    spec_esc = {}
    for mod in MODELS:
        se = {}
        for side, key in (("X", "Z_errors_flip_plusbar"), ("Z", "X_errors_flip_zerobar")):
            V = A.rep_freedom(side, mod)
            if len(V) == 0:
                se[key] = "n/a"
            else:
                w, _ = min_weight(A.detector_rows(side, mod), V, A.allowed(side), spec_wmax)
                se[key] = w if w is not None else ">%d" % spec_wmax
        if mod in escape:
            tmin = min([v for v in escape[mod] if v is not None], default=None)
            vals = [v for v in se.values() if isinstance(v, int)]
            se["S2_ok"] = bool(tmin is None or all(v >= tmin for v in vals))
        spec_esc[mod] = se
    spectators["spectator_escape"] = spec_esc
    nO, nP, nB = len(emb.zero), len(emb.plus), len(emb.bell)
    nGZ, nGX = len(emb.ghz_z), len(emb.ghz_x)
    a_X = nP + nB + nGZ + 2 * nGX
    a_Z = nO + nB + 2 * nGZ + nGX
    lhs = dims["dim_DX"] - dims["dim_DZ"]
    rhs = a_X + gf2.rank(A.QX) - h.rank_HZ - fX
    rhs2 = -(a_Z + gf2.rank(A.QZ) - h.rank_HX - fZ)
    identities = dict(sum_rule=bool(fX + fZ == k - m), detector_identity=dict(lhs=int(lhs), rhs=int(rhs),
                                                                              rhs_mirror=int(rhs2),
                                                                              ok=bool(lhs == rhs == rhs2)),
                      a_X=a_X, a_Z=a_Z)
    # (7) C2
    c2 = check_inner_action(inner)
    # C3 strict (only where N1 forces full lifts)
    c3 = None
    if inner.full_lift[0] or inner.full_lift[1]:
        c3 = True
        for side, flag, Hk, Q in (("X", inner.full_lift[0], h.HX, A.QX), ("Z", inner.full_lift[1], h.HZ, A.QZ)):
            if not flag:
                continue
            U = gf2.nullspace(Hk[:, S])          # operators of the other type in ker H supported inside S
            if len(U) and ((U.astype(np.int64) @ Q.T.astype(np.int64)) % 2).any():
                c3 = False
    # (8) stim cross-check
    stim_res = None
    if stim_check and exists:
        stim_res = _stim_crosscheck(A, {mod: dict(detail=detail[mod]) for mod in detail})
    # verdict
    esc_ok = False
    if exists:
        esc_ok = all((v is None) or v >= dt for v in escape[model])     # None = > wmax
    ok = bool(partition_ok and c1_ok and (c2.get("ok") in (True, None)) and esc_ok and identities["sum_rule"]
              and identities["detector_identity"]["ok"] and (stim_res is None or stim_res["ok"]))
    if c2.get("ok") is None:
        notes.append("C2 not verified (%s)" % c2.get("note"))
    if c2.get("kind") == "fold_HXY":
        notes.append("C2 fold_HXY: code-level tableau only; the GHZ(5) ancilla of the circuit is not checked")
    rep = VerificationReport(ok=ok, partition_ok=bool(partition_ok), c1=c1, c2=c2, c3_strict=c3, dims=dims,
                             escape=escape, escape_per_target=escape_per_target, witnesses=witnesses,
                             spectators=spectators, identities=identities, stim_crosscheck=stim_res, notes=notes,
                             model=model, seconds=round(time.time() - t0, 3), distance=dt,
                             inner_distance=int(inner.d), harm_counts=harm_counts)
    return rep
