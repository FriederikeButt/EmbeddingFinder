"""Small CSS inner codes Q (k_Q = 1) that are embedded into a host.

One position convention per code; ``labels[p]`` is the displayed label of position p.
  steane  [[7,1,3]]   position p <-> label p + 1; faces (X and Z stabilizers) = {j : bit k of j set}, k = 0, 1, 2
                      (labels [1,3,5,7], [2,3,6,7], [4,5,6,7]); X̄ = Z̄ = all 7.
  usc13   [[13,1,3]]  unrotated d = 3 surface code; data at (r, c), r + c even, in a 5 x 5 grid, position = row-major
                      index, label p + 1; X checks at (odd r, even c), Z checks at (even r, odd c); X̄ = top row,
                      Z̄ = left column.
  rsc9    [[9,1,3]]   rotated d = 3 surface code: (r, c) -> 3r + c, label p + 1;
                      Q_X = <{0,1,3,4}, {4,5,7,8}, {1,2}, {6,7}>, Q_Z = <{1,2,4,5}, {3,4,6,7}, {0,3}, {5,8}>;
                      X̄ = {0,3,6}, Z̄ = {0,1,2}.  No fold-transversal H, so no check declared.
  qrm15   [[15,1,3]]  quantum Reed-Muller; label j = p + 1 read as a vector of F_2^4; X stabilizers X_k = {j : bit k},
                      Z stabilizers X_k sets plus Z_kl = {j : bits k and l}; X̄ = Z̄ = all 15.
``full_lift`` = (N1 forces D_X|S = Q_X, N1 forces D_Z|S = Q_Z): Steane (True, True), qrm15 (True, False), usc13
(False, False); rsc9 (False, False) is the conservative choice (inferred, it only disables a
pre-filter).
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Optional, Tuple

import numpy as np

from .. import gf2

__all__ = ["CheckSpec", "InnerCode", "steane", "usc13", "usc", "cc19", "rsc9", "rsc", "qrm15", "inner_automorphisms",
           "inner_isomorphism", "by_name", "CATALOG_MATCH"]


@dataclass(frozen=True, eq=False)
class CheckSpec:
    """The fault-tolerant logical check of an inner code (e.g. the check of a magic state on the inner code).

    Attributes
    ----------
    kind : str
        ``"transversal_HXY"`` (H_XY on every qubit, possibly with a conjugate gate on the positions in
        ``pattern``), ``"fold_HXY"`` (fold-transversal H_XY over the involution ``fold``), ``"transversal_T"``,
        or ``"none"``.
    verifiable : bool
        Whether :func:`embedfind.verify` can check the action exactly (C2).
    fold : tuple of int, optional
        For ``fold_HXY``: the X↔Z exchanging involution of positions.
    pattern : tuple of int, optional
        For ``transversal_HXY``: 1 where the conjugate gate is applied (None = nowhere).
    """
    kind: str            # "transversal_HXY" | "transversal_T" | "fold_HXY" | "none"
    verifiable: bool
    fold: Optional[Tuple[int, ...]] = None   # fold_HXY: the X<->Z exchanging involution of positions (fold[p])
    pattern: Optional[Tuple[int, ...]] = None  # transversal_HXY: a_p = 1 -> conjugate gate on position p (H_XY then Z,
    #                                            i.e. X -> -Y, Z -> -Z; the S†/T† positions); None = all a_p = 0


def _ro(M) -> np.ndarray:
    A = gf2.as_matrix(M).copy()
    A.flags.writeable = False
    return A


@dataclass(frozen=True, eq=False)
class InnerCode:
    """A small CSS code with one logical qubit, to be embedded in a host.

    Get one from the catalogue (:func:`steane`, :func:`usc13`, :func:`usc`, :func:`rsc9`, :func:`rsc`,
    :func:`qrm15`, :func:`cc19`, :func:`by_name`) or build your own with :meth:`from_supports` /
    :meth:`from_matrices`. Immutable.

    Attributes
    ----------
    name : str
    QX, QZ : ndarray
        X-check and Z-check matrices over the n positions.
    LX, LZ : ndarray, shape (1, n)
        Logical X̄ and Z̄.
    d : int
        Distance min(d_X, d_Z).
    check : CheckSpec
        The fault-tolerant check.
    labels : tuple
        Display label per position (figures, text output).
    automorphisms : tuple of tuples
        Position permutations that preserve the code (σ[p] = image of p).
    automorphisms_complete : bool
        False if ``automorphisms`` is only a subgroup.
    full_lift : (bool, bool)
        Whether every embedding must reproduce all X / Z stabilizers from host checks (used by a pre-filter).
    coords : tuple of (row, column), optional
        Qubit positions for figures.
    distances : (int, int), optional
        (d_X, d_Z) if computed.
    notes : tuple of str
        How a custom code was built and what was derived.
    """
    name: str
    QX: np.ndarray
    QZ: np.ndarray
    LX: np.ndarray
    LZ: np.ndarray
    d: int
    check: CheckSpec
    labels: Tuple[int, ...]
    automorphisms: Tuple[Tuple[int, ...], ...] = ()
    full_lift: Tuple[bool, bool] = (False, False)
    diagram: Optional[str] = None
    coords: Optional[Tuple[Tuple[float, float], ...]] = None    # (row, column) per position, for diagrams
    automorphisms_complete: bool = True     # False: ``automorphisms`` is a subgroup (nauty, grid symmetries, or none)
    distances: Optional[Tuple[int, int]] = None   # (d_X, d_Z) = minimum weights of X-type / Z-type logicals, if computed
    notes: Tuple[str, ...] = ()             # how the code was built / derived (from_matrices)
    aut_generators: Optional[Tuple[Tuple[int, ...], ...]] = None   # generators of ``automorphisms`` if known

    def __post_init__(self):
        for f in ("QX", "QZ"):
            object.__setattr__(self, f, _ro(getattr(self, f)))
        for f in ("LX", "LZ"):
            object.__setattr__(self, f, _ro(np.array(getattr(self, f)).reshape(1, -1)))
        n = self.QX.shape[1]
        if not (self.QZ.shape[1] == self.LX.shape[1] == self.LZ.shape[1] == len(self.labels) == n):
            raise ValueError("inconsistent sizes")
        mul = lambda A, B: (A.astype(np.int64) @ B.T.astype(np.int64)) % 2
        if mul(self.QX, self.QZ).any() or mul(self.QX, self.LZ).any() or mul(self.QZ, self.LX).any():
            raise ValueError("inner code: stabilizers / logicals do not commute")
        if int(mul(self.LX, self.LZ)[0, 0]) != 1:
            raise ValueError("inner code: L_X . L_Z != 1")
        if n - gf2.rank(self.QX) - gf2.rank(self.QZ) != 1:
            raise ValueError("inner code must have k = 1")

    # ------------------------------------------------------------------ constructors (codes/custom.py)
    @classmethod
    def from_matrices(cls, QX, QZ, LX=None, LZ=None, **kw) -> "InnerCode":
        """Build a custom inner code (any CSS code with one logical qubit) from its check matrices.

        The input is validated and everything else is derived exactly: minimum-weight logicals (if not given), the
        distances (d_X, d_Z), a fault-tolerant check, and the automorphism group. A code that is a relabelled
        catalogue code gets that code's name, check and group (``match_catalog=True``). ``q.notes`` records what
        was derived and how.

        Parameters
        ----------
        QX, QZ : array of 0/1, shape (rows, n)
            X-check and Z-check matrices (dependent rows allowed; zero rows are dropped).
        LX, LZ : array of 0/1, shape (n,), optional
            Logical X̄ and Z̄. Default: minimum-weight representatives.
        d : int, optional
            Expected distance; ``ValueError`` if it differs from the computed one.
        name : str, optional
            Default: the matched catalogue name, else ``custom[[n,1,d]]-<hash>``.
        labels : list, optional
            Display label per position (default 1..n).
        coords : list of (row, column), optional
            Position of every qubit in figures.
        check : str, default "auto"
            Fault-tolerant check: ``"auto"`` tries transversal H_XY (self-dual codes), fold-transversal H_XY and
            transversal T, each verified exactly; or one of ``"transversal_HXY"``, ``"fold_HXY"``,
            ``"transversal_T"``, ``"none"``.
        fold, pattern : optional
            The fold involution / the S-S† pattern, if you want to give them yourself.
        automorphisms : "auto", "none" or list of permutations, default "auto"
        match_catalog : bool, default True

        Raises
        ------
        ValueError
            With the computed numbers, if the checks do not commute, k ≠ 1, the logicals are invalid, ``d`` is wrong
            or a requested check fails.

        Examples
        --------
        >>> import numpy as np
        >>> H = np.array([[1, 0, 1, 0, 1, 0, 1], [0, 1, 1, 0, 0, 1, 1], [0, 0, 0, 1, 1, 1, 1]])
        >>> q = InnerCode.from_matrices(H, H)
        >>> q.name, q.d
        ('steane', 3)
        """
        from .custom import from_matrices
        return from_matrices(QX, QZ, LX, LZ, **kw)

    @classmethod
    def from_supports(cls, n, X, Z, LX=None, LZ=None, **kw) -> "InnerCode":
        """Build a custom inner code from check supports; as :meth:`from_matrices`, with every row given as a
        list of positions 0..n-1.

        Examples
        --------
        >>> q = InnerCode.from_supports(7, X=[[0, 2, 4, 6], [1, 2, 5, 6], [3, 4, 5, 6]],
        ...                                Z=[[0, 2, 4, 6], [1, 2, 5, 6], [3, 4, 5, 6]])
        >>> q.name, q.d, q.check.kind
        ('steane', 3, 'transversal_HXY')
        """
        from .custom import from_supports
        return from_supports(n, X, Z, LX, LZ, **kw)

    @classmethod
    def load(cls, path) -> "InnerCode":
        """read a JSON file (the "inner" block of schema /2, or a whole embedding file) or an .npz file"""
        from .custom import load
        return load(path)

    def save(self, path) -> None:
        """write JSON (``spec2()``, complete) or .npz (matrices, labels, coords; the rest is derived again on load)"""
        from .custom import save
        save(self, path)

    @property
    def n(self) -> int:
        """number of qubits (positions)"""
        return int(self.QX.shape[1])

    @property
    def dim_QX(self) -> int:
        """rank of Q_X"""
        return gf2.rank(self.QX)

    @property
    def dim_QZ(self) -> int:
        """rank of Q_Z"""
        return gf2.rank(self.QZ)

    def multi(self, m: int):
        """Q^m on positions p = n_Q * c + a (c < m): (QX, QZ, LX, LZ) with LX[t] = L_X on block t."""
        n = self.n
        QX = np.zeros((m * len(self.QX), m * n), np.uint8)
        QZ = np.zeros((m * len(self.QZ), m * n), np.uint8)
        LX = np.zeros((m, m * n), np.uint8)
        LZ = np.zeros((m, m * n), np.uint8)
        for c in range(m):
            QX[c * len(self.QX):(c + 1) * len(self.QX), c * n:(c + 1) * n] = self.QX
            QZ[c * len(self.QZ):(c + 1) * len(self.QZ), c * n:(c + 1) * n] = self.QZ
            LX[c, c * n:(c + 1) * n] = self.LX[0]
            LZ[c, c * n:(c + 1) * n] = self.LZ[0]
        return QX, QZ, LX, LZ

    def exact_distance(self) -> Tuple[int, int]:
        """(d_X, d_Z) by brute force (n <= ~20)."""
        out = []
        for det, stab, anti in ((self.QZ, self.QX, self.LZ), (self.QX, self.QZ, self.LX)):
            dd = None
            for w in range(1, self.n + 1):
                for supp in itertools.combinations(range(self.n), w):
                    e = np.zeros(self.n, np.int64)
                    e[list(supp)] = 1
                    if not ((det.astype(np.int64) @ e) % 2).any() and not gf2.in_span(e, stab):
                        dd = w
                        break
                if dd is not None:
                    break
            out.append(dd)
        return tuple(out)

    def spec(self) -> dict:
        """JSON-able description (schema /1 fields)"""
        return {"name": self.name, "QX": self.QX.tolist(), "QZ": self.QZ.tolist(), "LX": self.LX[0].tolist(),
                "LZ": self.LZ[0].tolist(), "d": self.d, "check": {"kind": self.check.kind, "verifiable": self.check.verifiable,
                                         "fold": list(self.check.fold) if self.check.fold else None},
                "labels": list(self.labels), "full_lift": list(self.full_lift), "diagram": self.diagram}

    def spec2(self) -> dict:
        """the "inner" block of schema /2: ``spec()`` plus check pattern and coords"""
        d = self.spec()
        d["check"]["pattern"] = list(self.check.pattern) if self.check.pattern else None
        d["coords"] = [list(c) for c in self.coords] if self.coords else None
        d["distances"] = list(self.distances) if self.distances else None
        d["automorphisms_complete"] = bool(self.automorphisms_complete)
        if not self.is_catalog():
            d["automorphism_generators"] = [list(map(int, g)) for g in self.generators()]
        return d

    def is_catalog(self) -> bool:
        """True if ``by_name(name)`` is this code (same matrices, logicals and labels)"""
        try:
            q = by_name(self.name)
        except KeyError:
            return False
        return (q is self) or (np.array_equal(q.QX, self.QX) and np.array_equal(q.QZ, self.QZ)
                               and np.array_equal(q.LX, self.LX) and np.array_equal(q.LZ, self.LZ)
                               and tuple(q.labels) == tuple(self.labels))

    def generators(self) -> Tuple[Tuple[int, ...], ...]:
        """generators of ``automorphisms`` (stored ones, else a greedy generating set; () for the trivial group)"""
        if self.aut_generators is not None:
            return tuple(self.aut_generators)
        auts = [tuple(a) for a in self.automorphisms if tuple(a) != tuple(range(self.n))]
        if not auts:
            return ()
        from ..symmetry import _generators
        return tuple(_generators(sorted(set(auts) | {tuple(range(self.n))})))


# ------------------------------------------------------------------------------------------------ automorphisms
def _span_ints(M):
    B = gf2.span_basis(M)
    out = {0}
    for v in B:
        x = gf2.toint(v)
        out |= {y ^ x for y in out}
    return out


def _closure(gens, n, max_elements: int = 200000):
    """the group generated by permutations ``gens`` of range(n) (BFS over products), as a set of tuples"""
    ident = tuple(range(n))
    out, frontier = {ident}, [ident]
    while frontier:
        nxt = []
        for p in frontier:
            for g in gens:
                q = tuple(g[p[i]] for i in range(n))
                if q not in out:
                    out.add(q)
                    nxt.append(q)
                    if len(out) > max_elements:
                        raise ValueError("group closure exceeds %d elements" % max_elements)
        frontier = nxt
    return out


def _stored_group(name, QX, QZ):
    """the automorphism group stored by tools/make_inner_aut.py: generators re-verified exactly (each maps span Q_X and
    span Q_Z onto themselves), closure, order compared with the stored order (the exact finder's count)."""
    import json
    import os
    fn = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "inner_aut", name + ".json")
    d = json.load(open(fn))
    n = QX.shape[1]
    SX, SZ = _span_ints(QX), _span_ints(QZ)
    for g in d["generators"]:
        if sorted(g) != list(range(n)):
            raise ValueError("stored generator is not a permutation")
        for S in (SX, SZ):
            for v in gf2.span_basis(QX if S is SX else QZ):
                x = gf2.toint(v)
                y = 0
                for q in range(n):
                    if x >> q & 1:
                        y |= 1 << g[q]
                if y not in S:
                    raise ValueError("stored generator is not an automorphism of %s" % name)
    gens = tuple(tuple(g) for g in d["generators"])
    G = _closure(gens, n)
    if len(G) != d["order"]:
        raise ValueError("closure of the stored generators has %d elements, stored order %d" % (len(G), d["order"]))
    return tuple(sorted(G)), gens


def _completion_order(n, spans):
    """position order for the backtracking: greedily take the position that completes the most low-weight span
    elements (weight-weighted), so that span tests prune early.  Deterministic (ties -> smallest index)."""
    els = sorted((v for S in spans for v in S if v), key=lambda v: (gf2.popcount(v), v))
    els = els[:4000]
    order, chosen = [], 0
    while len(order) < n:
        best, bkey = None, None
        for q in range(n):
            if chosen >> q & 1:
                continue
            c = chosen | (1 << q)
            score = 0.0
            near = 0
            for v in els:
                if v >> q & 1:
                    rest = gf2.popcount(v & ~c)
                    if rest == 0:
                        score += 1.0 / gf2.popcount(v)
                    else:
                        near += 1.0 / (gf2.popcount(v) * (1 + rest))
            key = (score, near, -q)
            if bkey is None or key > bkey:
                best, bkey = q, key
        order.append(best)
        chosen |= 1 << best
    return order


def _span_maps(n, src, dst, limit: Optional[int] = None):
    """All position permutations σ with σ(src[k]) = dst[k] for k = 0, 1 (src, dst: pairs of span sets as ints).
    Exact backtracking: positions are assigned in a completion order (``_completion_order``; index
    order is too slow for cc19 and usc(4)); every source element whose support is fully assigned must map into the target
    span (equal sizes then give equality); per-position weight signatures prune.  Sorted list of tuples (σ[p] = image
    of position p); does not depend on the search order (only ``limit`` truncation does)."""
    if any(len(s) != len(t) for s, t in zip(src, dst)):
        return []

    def sig(spans):
        s = []
        for p in range(n):
            t = []
            for S in spans:
                cnt = {}
                for v in S:
                    if v >> p & 1:
                        w = gf2.popcount(v)
                        cnt[w] = cnt.get(w, 0) + 1
                t.append(tuple(sorted(cnt.items())))
            s.append(tuple(t))
        return s

    sig_src, sig_dst = sig(src), sig(dst)
    if sorted(sig_src) != sorted(sig_dst):
        return []
    order = _completion_order(n, src)
    rank_of = {q: i for i, q in enumerate(order)}
    by_last = [[] for _ in range(n)]          # source elements grouped by the step that completes their support
    for k, S in enumerate(src):
        for v in S:
            if v:
                last = max(rank_of[p] for p in range(n) if v >> p & 1)
                by_last[last].append((k, v))
    out = []
    perm = [-1] * n
    used = [False] * n

    def image(v):
        r = 0
        while v:
            low = v & -v
            r |= 1 << perm[low.bit_length() - 1]
            v ^= low
        return r

    def rec(i):
        if limit is not None and len(out) >= limit:
            return
        if i == n:
            out.append(tuple(perm))
            return
        p = order[i]
        for q in range(n):
            if used[q] or sig_src[p] != sig_dst[q]:
                continue
            perm[p] = q
            if all(image(v) in dst[k] for k, v in by_last[i]):
                used[q] = True
                rec(i + 1)
                used[q] = False
            perm[p] = -1

    rec(0)
    return sorted(out)


def inner_automorphisms(QX, QZ, dual: bool = False, limit: Optional[int] = None):
    """All position permutations σ with σ(span Q_X) = span Q_X and σ(span Q_Z) = span Q_Z (``dual``: Q_X <-> Q_Z),
    by the exact backtracking of ``_span_maps``.  For k = 1 every such σ maps X̄ to X̄ (mod Q_X) because the
    normaliser is preserved and has one nontrivial class per type.  Sorted list of tuples (σ[p] = image of p)."""
    QX, QZ = gf2.as_matrix(QX), gf2.as_matrix(QZ)
    SX, SZ = _span_ints(QX), _span_ints(QZ)
    return _span_maps(QX.shape[1], (SX, SZ), (SZ, SX) if dual else (SX, SZ), limit)


EXACT_SPAN_LIMIT = 2 ** 17     # exact span-based methods only if 2^rk Q_X + 2^rk Q_Z <= this


def _exact_ok(QX, QZ) -> bool:
    return 2 ** gf2.rank(QX) + 2 ** gf2.rank(QZ) <= EXACT_SPAN_LIMIT


def _maps_logicals(perm, A, B) -> bool:
    """σ(X̄_A) in X̄_B + rs Q_X(B) and σ(Z̄_A) in Z̄_B + rs Q_Z(B)"""
    for LA, LB, QB in ((A.LX[0], B.LX[0], B.QX), (A.LZ[0], B.LZ[0], B.QZ)):
        img = np.zeros(A.n, np.uint8)
        img[[perm[p] for p in np.flatnonzero(LA)]] = 1
        diff = img ^ LB
        if diff.any() and not gf2.in_span(diff, QB):
            return False
    return True


def inner_isomorphism(A, B) -> Optional[Tuple[int, ...]]:
    """A position permutation σ (σ[p] = position in B of position p of A) that maps span Q_X(A) onto span Q_X(B),
    span Q_Z(A) onto span Q_Z(B) and the logical classes X̄, Z̄ of A onto those of B; None if there is none.
    Exact backtracking (``_span_maps``) when 2^rk Q_X + 2^rk Q_Z <= 2^17; above that only the identity is tried
    (equal row spaces and logical classes), so None there means "not matched", not "not isomorphic".  The identity is
    returned whenever it works."""
    if A.n != B.n or A.dim_QX != B.dim_QX or A.dim_QZ != B.dim_QZ:
        return None
    ident = tuple(range(A.n))
    same = (gf2.rank(np.vstack([A.QX, B.QX])) == A.dim_QX and gf2.rank(np.vstack([A.QZ, B.QZ])) == A.dim_QZ)
    if same and _maps_logicals(ident, A, B):          # identity first: equal row spaces need no relabelling
        return ident
    if not _exact_ok(A.QX, A.QZ):
        return None
    maps = _span_maps(A.n, (_span_ints(A.QX), _span_ints(A.QZ)), (_span_ints(B.QX), _span_ints(B.QZ)), limit=1)
    if not maps:
        return None
    if not _maps_logicals(maps[0], A, B):        # cannot happen for k = 1; kept as an exact guard
        return None
    return maps[0]


# ------------------------------------------------------------------------------------------------ codes
def _rows(n, sets, base=0):
    M = np.zeros((len(sets), n), np.uint8)
    for k, s in enumerate(sets):
        M[k, [x - base for x in s]] = 1
    return M


H7 = [[1, 3, 5, 7], [2, 3, 6, 7], [4, 5, 6, 7]]


@lru_cache(maxsize=None)
def steane() -> InnerCode:
    """Steane code [[7,1,3]]; self-dual, check transversal H_XY, X̄ = Z̄ = all 7 qubits, 168 automorphisms."""
    Q = _rows(7, H7, base=1)
    one = np.ones((1, 7), np.uint8)
    aut = tuple(inner_automorphisms(Q, Q))
    return InnerCode("steane", Q, Q, one, one, 3, CheckSpec("transversal_HXY", True), tuple(range(1, 8)),
                     automorphisms=aut, full_lift=(True, True), diagram="steane_triangle")


USC_POS = tuple((r, c) for r in range(5) for c in range(5) if (r + c) % 2 == 0)


def _usc_matrices(d: int):
    """unrotated surface code [[d^2 + (d-1)^2, 1, d]] on a (2d-1) x (2d-1) grid: data at (r, c) with r + c even
    (position = row-major index), X checks at (odd r, even c), Z checks at (even r, odd c), X̄ = top row,
    Z̄ = left column.  d = 3 gives exactly the usc13 matrices (same rows, same order)."""
    g = 2 * d - 1
    pos = tuple((r, c) for r in range(g) for c in range(g) if (r + c) % 2 == 0)
    idx = {p: k for k, p in enumerate(pos)}
    n = len(pos)
    nb = lambda r, c: sorted(idx[(r + a, c + b)] for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1)) if (r + a, c + b) in idx)
    QX = _rows(n, [nb(r, c) for r in range(1, g, 2) for c in range(0, g, 2)])
    QZ = _rows(n, [nb(r, c) for r in range(0, g, 2) for c in range(1, g, 2)])
    LX = _rows(n, [[idx[(0, c)] for c in range(0, g, 2)]])
    LZ = _rows(n, [[idx[(r, 0)] for r in range(0, g, 2)]])
    fold = tuple(idx[(c, r)] for (r, c) in pos)          # reflection in the main diagonal: X checks <-> Z checks
    return pos, QX, QZ, LX, LZ, fold


def _geometric_auts(pos, QX, QZ):
    """the four grid symmetries that keep the check types (identity, both mirrors, 180° rotation), each verified
    exactly (row spaces of Q_X and Q_Z preserved); used where the exact finder is too large (2^rank > 2^17)"""
    g = max(r for r, _ in pos) + 1
    idx = {p: k for k, p in enumerate(pos)}
    out = []
    for f in (lambda r, c: (r, c), lambda r, c: (g - 1 - r, c), lambda r, c: (r, g - 1 - c),
              lambda r, c: (g - 1 - r, g - 1 - c)):
        perm = tuple(idx[f(r, c)] for (r, c) in pos)
        ok = True
        for Q in (QX, QZ):
            P = np.zeros_like(Q)
            P[:, list(perm)] = Q
            ok = ok and gf2.rank(np.vstack([Q, P])) == gf2.rank(Q)
        if ok:
            out.append(perm)
    return tuple(sorted(out))


@lru_cache(maxsize=None)
def usc(d: int) -> InnerCode:
    """unrotated surface code of distance d (``_usc_matrices``): usc(3) is usc13 (identical object), usc(4) = [[25,1,4]]
    'usc25', usc(5) = [[41,1,5]] 'usc41'.  Check: fold-transversal H_XY over the main diagonal (S on the diagonal,
    CZ on mirrored pairs), verified by ``verify.check_inner_action``.  Automorphisms: exact finder for d <= 4; for
    d >= 5 the four verified grid symmetries only (a subgroup; the exact finder would enumerate 2^20-element spans)."""
    if d == 3:
        return usc13()
    if d < 2:
        raise ValueError("usc(d) needs d >= 2")
    pos, QX, QZ, LX, LZ, fold = _usc_matrices(d)
    n = len(pos)
    aut = tuple(inner_automorphisms(QX, QZ)) if d <= 4 else _geometric_auts(pos, QX, QZ)
    return InnerCode("usc%d" % n, QX, QZ, LX, LZ, d, CheckSpec("fold_HXY", True, fold=fold), tuple(range(1, n + 1)),
                     automorphisms=aut, full_lift=(False, False), diagram="grid%d" % (2 * d - 1), coords=pos,
                     automorphisms_complete=d <= 4, distances=(d, d))


@lru_cache(maxsize=None)
def usc13() -> InnerCode:
    """unrotated surface code [[13,1,3]] on a 5 x 5 grid (data at r + c even); check fold-transversal H_XY;
    X̄ = top row, Z̄ = left column. Same as ``usc(3)``."""
    pos, QX, QZ, LX, LZ, fold = _usc_matrices(3)
    assert pos == USC_POS
    aut = tuple(inner_automorphisms(QX, QZ))
    return InnerCode("usc13", QX, QZ, LX, LZ, 3, CheckSpec("fold_HXY", True, fold=fold), tuple(range(1, 14)),
                     automorphisms=aut,
                     full_lift=(False, False), diagram="grid5", coords=USC_POS)


def _cc666_19():
    """6.6.6 colour code [[19,1,5]]: triangular lattice points (a, b), a, b >= 0, a + b <= 6;
    plaquette centres (a - b - 1) = 0 mod 3, qubits the other 19 points in the enumeration order below; a plaquette = the
    qubits among the 6 neighbours of a centre, kept if >= 4 (3 hexagons, 6 boundary squares).  Sublattice
    A = {(a - b - 1) = 1 mod 3} (10 qubits), B = {= 2 mod 3} (9 qubits)."""
    L, c0 = 6, 1
    Q = [(a, b) for a in range(L + 1) for b in range(L + 1 - a) if (a - b - c0) % 3 != 0]
    idx = {q: i for i, q in enumerate(Q)}
    nb = lambda a, b: [(a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1), (a + 1, b - 1), (a - 1, b + 1)]
    rows = []
    for a in range(-1, L + 2):
        for b in range(-1, L + 2):
            if (a - b - c0) % 3 == 0:
                s = [idx[q] for q in nb(a, b) if q in idx]
                if len(s) >= 4:
                    rows.append(s)
    B = [i for i, (a, b) in enumerate(Q) if (a - b - c0) % 3 == 2]
    return Q, _rows(len(Q), rows), B


@lru_cache(maxsize=None)
def cc19() -> InnerCode:
    """6.6.6 triangular colour code [[19,1,5]] ('cc19', alias 'cc666_19'), (label = position + 1).  Self-dual: Q_X = Q_Z = the 9 plaquettes, X̄ = Z̄ = all 19.  Check: transversal H_XY with the
    sublattice pattern (a_p = 1 on sublattice B, where the conjugate gate acts), verified by stim tableau in
    ``verify.check_inner_action``.  Automorphisms: the full span-preserving group, 41 472 elements, computed once by the
    exact finder and stored as generators (data/inner_aut/cc19.json; re-verified and closed on construction).  coords = Cartesian (row, column) = (-b·√3/2, a + b/2) of the triangular (a, b)."""
    Q, C, B = _cc666_19()
    n = len(Q)
    one = np.ones((1, n), np.uint8)
    pattern = tuple(1 if p in set(B) else 0 for p in range(n))
    aut, gens = _stored_group("cc19", C, C)    # 41 472 elements (exact finder, tools/make_inner_aut.py)
    coords = tuple((round(-b * 3 ** 0.5 / 2, 6), a + b / 2) for (a, b) in Q)
    return InnerCode("cc19", C, C, one, one, 5, CheckSpec("transversal_HXY", True, pattern=pattern),
                     tuple(range(1, n + 1)), automorphisms=aut, full_lift=(False, False), diagram=None, coords=coords,
                     distances=(5, 5), aut_generators=gens)


@lru_cache(maxsize=None)
def rsc9() -> InnerCode:
    """rotated surface code [[9,1,3]] on a 3 x 3 grid; no fault-tolerant H_XY check declared. Same as ``rsc(3)``."""
    QX = _rows(9, [{0, 1, 3, 4}, {4, 5, 7, 8}, {1, 2}, {6, 7}])
    QZ = _rows(9, [{1, 2, 4, 5}, {3, 4, 6, 7}, {0, 3}, {5, 8}])
    LX, LZ = _rows(9, [{0, 3, 6}]), _rows(9, [{0, 1, 2}])
    aut = tuple(inner_automorphisms(QX, QZ))
    return InnerCode("rsc9", QX, QZ, LX, LZ, 3, CheckSpec("none", False), tuple(range(1, 10)), automorphisms=aut,
                     full_lift=(False, False), diagram=None, coords=tuple((r, c) for r in range(3) for c in range(3)))


def _rsc_matrices(d: int):
    """rotated surface code [[d^2, 1, d]]: data (r, c) in a d x d grid, position d·r + c.  Bulk plaquette with top-left
    corner (i, j) (0 <= i, j <= d-2) on (i, j), (i, j+1), (i+1, j), (i+1, j+1): X if i + j even, else Z.  Weight-2
    boundary checks: X on the top row (virtual corner (-1, j), j odd) and the bottom row ((d-1, j), d-1+j even);
    Z on the left column ((i, -1), i even) and the right column ((i, d-1), i+d-1 odd).  X̄ = left column, Z̄ = top row.
    Row order: X bulk, X top, X bottom; Z bulk, Z left, Z right.  d = 3 gives the spans of rsc9."""
    P = lambda r, c: d * r + c
    xb, zb = [], []
    for i in range(d - 1):
        for j in range(d - 1):
            s = sorted({P(i, j), P(i, j + 1), P(i + 1, j), P(i + 1, j + 1)})
            (xb if (i + j) % 2 == 0 else zb).append(s)
    xt = [[P(0, j), P(0, j + 1)] for j in range(d - 1) if j % 2 == 1]
    xbo = [[P(d - 1, j), P(d - 1, j + 1)] for j in range(d - 1) if (d - 1 + j) % 2 == 0]
    zl = [[P(i, 0), P(i + 1, 0)] for i in range(d - 1) if i % 2 == 0]
    zr = [[P(i, d - 1), P(i + 1, d - 1)] for i in range(d - 1) if (i + d - 1) % 2 == 1]
    n = d * d
    QX, QZ = _rows(n, xb + xt + xbo), _rows(n, zb + zl + zr)
    LX, LZ = _rows(n, [[P(r, 0) for r in range(d)]]), _rows(n, [[P(0, c) for c in range(d)]])
    return QX, QZ, LX, LZ, tuple((float(r), float(c)) for r in range(d) for c in range(d))


@lru_cache(maxsize=None)
def rsc(d: int) -> InnerCode:
    """rotated surface code of distance d (``_rsc_matrices``); rsc(3) is rsc9 (identical object).  d >= 4 is built by
    ``InnerCode.from_matrices`` (distance, check spec and automorphisms derived and verified; d given and checked)."""
    if d == 3:
        return rsc9()
    if d < 2:
        raise ValueError("rsc(d) needs d >= 2")
    QX, QZ, LX, LZ, coords = _rsc_matrices(d)
    return InnerCode.from_matrices(QX, QZ, LX, LZ, d=d, name="rsc%d" % (d * d), coords=coords, match_catalog=False)


def _gl4_perms():
    """GL(4,2) acting on labels j = p + 1 in F_2^4 \\ {0}: σ(p) = M(p + 1) - 1 (20160 elements)."""
    vec = lambda j: np.array([(j >> k) & 1 for k in range(4)], np.int64)
    out = []
    for bits in itertools.product((0, 1), repeat=16):
        M = np.array(bits, np.int64).reshape(4, 4)
        if gf2.rank(M) < 4:
            continue
        img = []
        for p in range(15):
            w = (M @ vec(p + 1)) % 2
            img.append(int(sum(int(w[k]) << k for k in range(4))) - 1)
        out.append(tuple(img))
    return sorted(out)


@lru_cache(maxsize=None)
def qrm15() -> InnerCode:
    """quantum Reed-Muller code [[15,1,3]]; check transversal T; X̄ = Z̄ = all 15 qubits; automorphism group
    GL(4,2) (20 160 elements)."""
    L = list(range(1, 16))
    lin = [[j for j in L if (j >> k) & 1] for k in range(4)]
    quad = [[j for j in L if (j >> a) & 1 and (j >> b) & 1] for a, b in itertools.combinations(range(4), 2)]
    QX = _rows(15, lin, base=1)
    QZ = _rows(15, lin + quad, base=1)
    one = np.ones((1, 15), np.uint8)
    return InnerCode("qrm15", QX, QZ, one, one, 3, CheckSpec("transversal_T", True), tuple(L),
                     automorphisms=tuple(_gl4_perms()), full_lift=(True, False), diagram="qrm4x4")


_BY_NAME = {"steane": steane, "steane7": steane, "usc13": usc13, "rsc9": rsc9, "qrm15": qrm15, "cc19": cc19,
            "cc666_19": cc19, "usc25": lambda: usc(4), "usc41": lambda: usc(5), "rsc25": lambda: rsc(5)}


# catalog codes tried by from_matrices(match_catalog=True), in this order (usc41 is above the exact-span limit)
CATALOG_MATCH = ("steane", "rsc9", "usc13", "qrm15", "cc19", "usc25")


def by_name(name: str) -> InnerCode:
    """catalogue inner code by name: ``steane``, ``usc13``, ``rsc9``, ``qrm15``, ``cc19``, ``usc25`` (= usc(4)),
    ``usc41`` (= usc(5)), ``rsc25`` (= rsc(5)); aliases ``steane7``, ``cc666_19``. KeyError if unknown."""
    return _BY_NAME[name]()
