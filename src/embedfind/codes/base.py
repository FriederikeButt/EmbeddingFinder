"""CSS codes: the generic ``Code`` (any H_X, H_Z) and exact minimum-weight logicals by SAT.

Logical basis: complement basis + symplectic Gram-Schmidt.  Distance: SAT with Tseitin XOR chains and a descending
ITotalizer bound.
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np

from .. import gf2

__all__ = ["Code", "min_weight_logical"]


def _frozen(M) -> np.ndarray:
    A = gf2.as_matrix(M).copy()
    A.flags.writeable = False
    return A


class Code:
    """A CSS code given by its X-check matrix ``HX`` and Z-check matrix ``HZ``; use it for any host.

    Rows may be dependent. The checks must commute (``ValueError`` otherwise). The stored arrays are read-only.

    Parameters
    ----------
    HX, HZ : array of 0/1, shape (rows, n)
    name : str, optional
    automorphisms : list of Automorphism, optional
        A known automorphism group. Without it, :func:`embedfind.symmetry.host_group` finds one with nauty
        (``pynauty``, optional) when a symmetric search needs it.

    Example::

        h = Code(HX, HZ, name="my_host")
        print(h.n, h.k)
        print(h.distance())       # exact (d_X, d_Z) by SAT
    """

    kind = "matrices"

    def __init__(self, HX, HZ, name: Optional[str] = None, automorphisms=None):
        HX, HZ = _frozen(HX), _frozen(HZ)
        if HX.shape[1] != HZ.shape[1]:
            raise ValueError("H_X and H_Z have different numbers of columns")
        if ((HX.astype(np.int64) @ HZ.T.astype(np.int64)) % 2).any():
            raise ValueError("H_X H_Z^T != 0: checks do not commute")
        self._HX, self._HZ = HX, HZ
        self.name = name
        self.automorphisms = tuple(automorphisms) if automorphisms is not None else None
        self._rkX = gf2.rank(HX)
        self._rkZ = gf2.rank(HZ)
        self._logicals: Optional[Tuple[np.ndarray, np.ndarray]] = None

    # ------------------------------------------------------------------ basic data
    @property
    def HX(self) -> np.ndarray:
        """X-check matrix (read-only)"""
        return self._HX

    @property
    def HZ(self) -> np.ndarray:
        """Z-check matrix (read-only)"""
        return self._HZ

    @property
    def n(self) -> int:
        """number of qubits"""
        return int(self._HX.shape[1])

    @property
    def k(self) -> int:
        """number of logical qubits, n − rank H_X − rank H_Z"""
        return self.n - self._rkX - self._rkZ

    @property
    def rank_HX(self) -> int:
        """rank of H_X over GF(2)"""
        return self._rkX

    @property
    def rank_HZ(self) -> int:
        """rank of H_Z over GF(2)"""
        return self._rkZ

    def __repr__(self) -> str:
        return "%s(%s, n=%d, k=%d)" % (type(self).__name__, self.name, self.n, self.k)

    def fingerprint(self) -> str:
        """sha256 of H_X ‖ H_Z (shapes included); identifies the host in saved embeddings."""
        import hashlib
        h = hashlib.sha256()
        for M in (self._HX, self._HZ):
            h.update(np.array(M.shape, np.int64).tobytes())
            h.update(np.ascontiguousarray(M, dtype=np.uint8).tobytes())
        return h.hexdigest()

    # ------------------------------------------------------------------ logicals
    def logical_basis(self) -> Tuple[np.ndarray, np.ndarray]:
        """(LX, LZ), k x n each, LX in ker H_Z, LZ in ker H_X, independent modulo the stabilizers, LX LZ^T = I."""
        if self._logicals is None:
            LX = gf2.complement_basis(self._HX, gf2.nullspace(self._HZ))
            LZc = gf2.complement_basis(self._HZ, gf2.nullspace(self._HX))
            assert len(LX) == len(LZc) == self.k
            if self.k:
                G = (LX.astype(np.int64) @ LZc.T.astype(np.int64)) % 2
                LZ = (gf2.inv(G).T.astype(np.int64) @ LZc.astype(np.int64)) % 2
            else:
                LZ = LZc
            LX, LZ = _frozen(LX), _frozen(LZ.astype(np.uint8).reshape(self.k, self.n))
            self._logicals = (LX, LZ)
        return self._logicals

    def is_stabilizer(self, v, kind: str) -> bool:
        """v in rs H_X (kind 'X') or rs H_Z (kind 'Z')."""
        return gf2.in_span(v, self._HX if kind == "X" else self._HZ)

    def is_logical(self, v, kind: str) -> bool:
        """v commutes with all checks of the other type and is not a stabilizer."""
        v = np.asarray(v, np.int64) % 2
        other = self._HZ if kind == "X" else self._HX
        return not ((other.astype(np.int64) @ v) % 2).any() and not self.is_stabilizer(v, kind)

    def distance(self, basis: str = "both", max_w: int = 16,
                 solver: str = "cadical195") -> Tuple[Optional[int], Optional[int]]:
        """Exact (d_X, d_Z) by SAT; d_X = min weight of an X-type logical.  ``None`` means "> max_w".
        ``basis`` 'X' or 'Z' computes one side only (the other entry is None)."""
        LX, LZ = self.logical_basis()
        dX = dZ = None
        if basis in ("both", "X"):
            dX = min_weight_logical(self._HZ, LZ, max_w, solver)[0]
        if basis in ("both", "Z"):
            dZ = min_weight_logical(self._HX, LX, max_w, solver)[0]
        return dX, dZ

    # ------------------------------------------------------------------ hooks (overridden by BB / tricycle)
    def known_automorphisms(self) -> list:
        """the automorphisms given at construction (subclasses: their known group)"""
        return list(self.automorphisms or ())

    def qubit_name(self, q: int) -> str:
        """display name of qubit q ("q<index>"; catalogue hosts use lattice names)"""
        return "q%d" % q

    def check_name(self, typ: str, r: int) -> str:
        """display name of row r of H_X (typ "X") or H_Z (typ "Z"): "X<r>" / "Z<r>"; catalogue hosts use lattice
        names"""
        if typ not in ("X", "Z"):
            raise ValueError("typ must be 'X' or 'Z'")
        return "%s%d" % (typ, r)

    def layout(self):
        """figure layout hook (None: the generic grid layout is used)"""
        return None

    def spec(self) -> dict:
        """JSON-able description of the host (``embedfind.embedding/1`` field ``host``)."""
        return {"type": "matrices", "HX": self._HX.tolist(), "HZ": self._HZ.tolist(), "name": self.name}


# ------------------------------------------------------------------------------------------------ SAT min weight
def _xor_var(lits: Sequence[int], nv: List[int], cl: List[List[int]]) -> int:
    """Tseitin chain; returns a literal equal to the parity of lits (lits non-empty)."""
    acc = lits[0]
    for b in lits[1:]:
        nv[0] += 1
        c = nv[0]
        cl.extend([[-c, acc, b], [-c, -acc, -b], [c, -acc, b], [c, acc, -b]])
        acc = c
    return acc


def min_weight_logical(Hdet, Lanti, max_w: int, solver: str = "cadical195"):
    """Exact minimum weight of e with Hdet e = 0 and Lanti e != 0 (some row of Lanti anticommutes), up to max_w.

    Returns (w, e) or (None, None) if no such e of weight <= max_w exists (or none at all).
    Method: Tseitin XOR chains + ITotalizer; first any solution, then a descending bound until UNSAT (exact).
    """
    from pysat.card import ITotalizer
    from pysat.solvers import Solver

    Hdet, Lanti = gf2.as_matrix(Hdet), gf2.as_matrix(Lanti)
    n = Hdet.shape[1] if Hdet.size else Lanti.shape[1]
    if len(Lanti) == 0:
        return None, None
    nv = [n]
    cl: List[List[int]] = []
    for row in Hdet:
        idx = [int(i) + 1 for i in np.flatnonzero(row)]
        if idx:
            cl.append([-_xor_var(idx, nv, cl)])
    ors = []
    for row in Lanti:
        idx = [int(i) + 1 for i in np.flatnonzero(row)]
        if idx:
            ors.append(_xor_var(idx, nv, cl))
    if not ors:
        return None, None
    cl.append(ors)
    ub = min(max_w, n)
    tot = ITotalizer(lits=list(range(1, n + 1)), ubound=ub, top_id=nv[0])
    best = None
    with Solver(name=solver, bootstrap_with=cl + tot.cnf.clauses) as s:
        bound = ub
        while bound >= 1:
            ok = s.solve(assumptions=[-tot.rhs[bound]] if bound < n else [])
            if not ok:
                break
            m = s.get_model()
            best = np.array([1 if m[i] > 0 else 0 for i in range(n)], np.uint8)
            bound = int(best.sum()) - 1
    tot.delete()
    if best is None:
        return None, None
    return int(best.sum()), best


def low_weight_vectors(Hker, w: int, limit: int = 100000, solver: str = "cadical195"):
    """All vectors of weight exactly w in ker Hker (SAT with blocking clauses; exact if fewer than ``limit``).
    Returns a list of sorted support tuples."""
    from pysat.card import CardEnc, EncType
    from pysat.solvers import Solver
    Hker = gf2.as_matrix(Hker)
    n = Hker.shape[1]
    nv = [n]
    cl: List[List[int]] = []
    for row in Hker:
        idx = [int(i) + 1 for i in np.flatnonzero(row)]
        if idx:
            cl.append([-_xor_var(idx, nv, cl)])
    card = CardEnc.equals(lits=list(range(1, n + 1)), bound=w, top_id=nv[0], encoding=EncType.seqcounter)
    out = []
    with Solver(name=solver, bootstrap_with=cl + card.clauses) as s:
        while len(out) < limit and s.solve():
            mdl = s.get_model()
            sup = tuple(i for i in range(n) if mdl[i] > 0)
            out.append(sup)
            s.add_clause([-(i + 1) for i in sup])
    return sorted(out)
