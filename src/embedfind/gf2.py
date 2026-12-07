"""Linear algebra over GF(2).

Two representations:

* numpy ``uint8`` arrays (rows = vectors); used for matrices up to a few hundred columns.
* Python ints as bit vectors (bit i = coordinate i); used in inner loops (annealing cost, enumeration).

"""
from __future__ import annotations

import itertools
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "as_matrix", "rref", "rank", "nullspace", "solve_affine", "solve_coef", "in_span", "span_basis",
    "complement_basis", "inv", "intersect", "quotient_dim", "span_elements",
    "toint", "fromint", "popcount", "IntBasis", "affine_solve_int", "combine",
]


# ---------------------------------------------------------------------------------------------------------- numpy
def as_matrix(M, n: Optional[int] = None) -> np.ndarray:
    """2-D uint8 copy of M reduced mod 2.  An empty input needs ``n`` (number of columns)."""
    A = np.array(M, dtype=np.int64)
    if A.size == 0:
        if n is None:
            n = A.shape[-1] if A.ndim == 2 else 0
        return np.zeros((0, n), np.uint8)
    if A.ndim == 1:
        A = A[None, :]
    return (A % 2).astype(np.uint8)


def rref(M, n: Optional[int] = None) -> Tuple[np.ndarray, List[int]]:
    """Reduced row echelon form.  Returns (R, pivots): R has rank(M) nonzero rows, pivots their pivot columns."""
    M = as_matrix(M, n).copy()
    rows, cols = M.shape
    piv: List[int] = []
    r = 0
    for c in range(cols):
        if r >= rows:
            break
        p = np.flatnonzero(M[r:, c])
        if len(p) == 0:
            continue
        p = int(p[0]) + r
        if p != r:
            M[[r, p]] = M[[p, r]]
        nz = np.flatnonzero(M[:, c])
        for i in nz:
            if i != r:
                M[i] ^= M[r]
        piv.append(c)
        r += 1
    return M[:r], piv


def rank(M) -> int:
    M = np.atleast_2d(np.array(M))
    if M.size == 0:
        return 0
    return len(rref(M)[1])


def nullspace(M, n: Optional[int] = None) -> np.ndarray:
    """Basis (rows) of {v : M v = 0}."""
    M = as_matrix(M, n)
    n = M.shape[1]
    if M.shape[0] == 0:
        return np.eye(n, dtype=np.uint8)
    R, piv = rref(M)
    pset = set(piv)
    free = [c for c in range(n) if c not in pset]
    B = np.zeros((len(free), n), dtype=np.uint8)
    for k, f in enumerate(free):
        B[k, f] = 1
        for i, pc in enumerate(piv):
            B[k, pc] = R[i, f]
    return B


def solve_affine(M, rhs) -> Optional[np.ndarray]:
    """One solution y of M y = rhs, or None."""
    M = as_matrix(M)
    rhs = np.array(rhs, dtype=np.int64).reshape(-1) % 2
    if M.shape[0] == 0:
        return np.zeros(M.shape[1], dtype=np.uint8)
    R, piv = rref(np.hstack([M, rhs[:, None].astype(np.uint8)]))
    if M.shape[1] in piv:
        return None
    y = np.zeros(M.shape[1], dtype=np.uint8)
    for i, pc in enumerate(piv):
        y[pc] = R[i, -1]
    return y


def solve_coef(H, v) -> Optional[np.ndarray]:
    """Coefficients c with c H = v, or None if v is not in the row space of H."""
    H = as_matrix(H)
    return solve_affine(H.T, v)


def in_span(v, M) -> bool:
    M = np.atleast_2d(np.array(M))
    v = np.array(v, dtype=np.int64) % 2
    if M.size == 0:
        return not np.any(v)
    return rank(np.vstack([M % 2, v[None, :] if v.ndim == 1 else v])) == rank(M)


def span_basis(M, n: Optional[int] = None) -> np.ndarray:
    """RREF basis of the row space."""
    return rref(M, n)[0]


def complement_basis(sub, full, n: Optional[int] = None) -> np.ndarray:
    """Rows of ``full`` that extend a basis of span(sub) to a basis of span(sub) + span(full) (greedy, in order)."""
    full = as_matrix(full, n)
    n = full.shape[1]
    basis = IntBasis()
    for v in as_matrix(sub, n):
        basis.add(toint(v))
    out = [v for v in full if basis.add(toint(v))]
    return np.array(out, dtype=np.uint8).reshape(len(out), n)


def inv(G) -> np.ndarray:
    """Inverse of a square invertible GF(2) matrix (raises ValueError if singular)."""
    G = as_matrix(G)
    k = G.shape[0]
    if G.shape != (k, k):
        raise ValueError("not square")
    R, piv = rref(np.hstack([G, np.eye(k, dtype=np.uint8)]))
    if piv[:k] != list(range(k)) or len(R) < k:
        raise ValueError("singular matrix")
    return R[:k, k:].copy()


def intersect(A, B, n: Optional[int] = None) -> np.ndarray:
    """Basis of span(A) ∩ span(B)."""
    A, B = as_matrix(A, n), as_matrix(B, n)
    n = A.shape[1]
    if len(A) == 0 or len(B) == 0:
        return np.zeros((0, n), np.uint8)
    # x = a A = b B  <=>  [a | b] [A; B] = 0
    K = nullspace(np.vstack([A, B]).T)
    if len(K) == 0:
        return np.zeros((0, n), np.uint8)
    V = (K[:, :len(A)].astype(np.int64) @ A.astype(np.int64)) % 2
    return span_basis(V.astype(np.uint8), n)


def quotient_dim(A, B) -> int:
    """dim(span A + span B) - dim(span B)."""
    A, B = np.atleast_2d(np.array(A)), np.atleast_2d(np.array(B))
    if A.size == 0:
        return 0
    if B.size == 0:
        return rank(A)
    return rank(np.vstack([A, B])) - rank(B)


def span_elements(M) -> Iterable[np.ndarray]:
    """All 2^r elements of the row span of the rows of M (M should be a basis; r <= ~20)."""
    M = as_matrix(M)
    for co in itertools.product((0, 1), repeat=M.shape[0]):
        v = np.zeros(M.shape[1], np.uint8)
        for c, r in zip(co, M):
            if c:
                v ^= r
        yield v


# ---------------------------------------------------------------------------------------------------------- ints
def toint(v) -> int:
    """bit vector -> int (bit i = v[i])."""
    r = 0
    for i in np.flatnonzero(np.asarray(v) % 2):
        r |= 1 << int(i)
    return r


def fromint(x: int, n: int) -> np.ndarray:
    return np.array([(x >> i) & 1 for i in range(n)], dtype=np.uint8)


def popcount(x: int) -> int:
    return bin(x).count("1")


class IntBasis:
    """Incremental GF(2) basis on int bit vectors, kept fully reduced (pivot = leading bit)."""

    __slots__ = ("piv", "order")

    def __init__(self, vectors: Iterable[int] = ()):
        self.piv: dict = {}
        self.order: List[int] = []
        for v in vectors:
            self.add(v)

    def reduce(self, v: int) -> int:
        for h in self.order:
            if v >> h & 1:
                v ^= self.piv[h]
        return v

    def add(self, v: int) -> bool:
        """Add v; returns True iff v was independent."""
        v = self.reduce(v)
        if not v:
            return False
        h = v.bit_length() - 1
        for k in self.order:
            if self.piv[k] >> h & 1:
                self.piv[k] ^= v
        self.piv[h] = v
        self.order.append(h)
        self.order.sort(reverse=True)
        return True

    def contains(self, v: int) -> bool:
        return self.reduce(v) == 0

    def rank(self) -> int:
        return len(self.piv)

    def vectors(self) -> List[int]:
        return [self.piv[h] for h in self.order]


def affine_solve_int(rows: Sequence[Tuple[int, int]]) -> Optional[int]:
    """rows = [(a, b)] meaning a·β = b (a an int bit vector, b a bit); one solution β (int) or None."""
    piv: dict = {}
    for a, b in rows:
        while a:
            h = a.bit_length() - 1
            if h not in piv:
                break
            pa, pb = piv[h]
            a ^= pa
            b ^= pb
        if a:
            piv[a.bit_length() - 1] = (a, b)
        elif b:
            return None
    sol = 0
    for h in sorted(piv):
        a, b = piv[h]
        rest = a & ~(1 << h)
        if b ^ (popcount(rest & sol) & 1):
            sol |= 1 << h
    return sol


def combine(coef: int, rows: Sequence[int]) -> int:
    """Σ_k coef_k rows[k] (coef an int bit vector)."""
    v = 0
    k = 0
    while coef:
        if coef & 1:
            v ^= rows[k]
        coef >>= 1
        k += 1
    return v
