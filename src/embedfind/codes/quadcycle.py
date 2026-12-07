"""Quadcycle codes (four-term abelian group-algebra codes; Menon et al., arXiv:2610.10731, Methods Eqs. 1-2, Table 2).

Convention (source ``quadcycle/q_codes.py`` ``quadcycle``, unchanged; ``regmat`` as for tricycle codes):
  G = Z_l x Z_m x Z_n, element (i, j, k) <-> index (i*m + j)*n + k, n_G = |G|; A, B, C, D = regmat(G, a|b|c|d).
  H_X = [[C^T, 0, B^T, D^T, 0, 0], [0, C^T, A^T, 0, D^T, 0], [A^T, B^T, 0, 0, 0, D^T], [0, 0, 0, A^T, B^T, C^T]]
  H_Z = [[B, A, C, 0, 0, 0], [D, 0, 0, C, 0, A], [0, D, 0, 0, C, B], [0, 0, D, B, A, 0]]
  (4 n_G rows each); qubit index s*n_G + g, sector s in {0, ..., 5} (names I..VI).
Catalog: q54 [[54,6,6]] and q72 [[72,6,8]] (``CODES[...]["pub"]`` there; distances exact by SAT in
``quadcycle/results/dist_q*_{X,Z}.json``).
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np

from .base import Code
from .tricycle import gelems, gidx, regmat

__all__ = ["QuadcycleCode"]

SECTORS = ("I", "II", "III", "IV", "V", "VI")


class QuadcycleCode(Code):
    """Quadcycle code (Menon et al., arXiv:2610.10731): six sectors I–VI of |G| qubits each, four group-algebra
    elements a, b, c, d (each a list of (i, j, k) tuples in G = Z_l × Z_m × Z_n).

    Examples
    --------
    >>> h = QuadcycleCode((3, 4, 1), a=[(0, 0, 0), (1, 1, 0)], b=[(0, 0, 0), (0, 1, 0)],
    ...                   c=[(1, 0, 0), (0, 1, 0)], d=[(0, 0, 0), (1, 0, 0), (2, 0, 0), (0, 2, 0)])
    >>> h.n, h.k                                   # the catalogue host q72 [[72,6,8]]
    (72, 6)
    """
    kind = "quadcycle"
    sectors = SECTORS

    def __init__(self, G: Sequence[int], a, b, c, d, name: Optional[str] = None, automorphisms=None):
        G = tuple(int(t) for t in G)
        if len(G) == 2:
            G = G + (1,)
        self.G = G
        norm = lambda T: tuple(tuple(int(t[i]) % G[i] if i < len(t) else 0 for i in range(3)) for t in T)
        self.a, self.b, self.c, self.d = norm(a), norm(b), norm(c), norm(d)
        A, B, C, D = (regmat(G, T) for T in (self.a, self.b, self.c, self.d))
        nG = A.shape[0]
        Z = np.zeros((nG, nG), np.uint8)
        At, Bt, Ct, Dt = A.T, B.T, C.T, D.T
        HX = np.block([[Ct, Z, Bt, Dt, Z, Z], [Z, Ct, At, Z, Dt, Z], [At, Bt, Z, Z, Z, Dt], [Z, Z, Z, At, Bt, Ct]]) % 2
        HZ = np.block([[B, A, C, Z, Z, Z], [D, Z, Z, C, Z, A], [Z, D, Z, Z, C, B], [Z, Z, D, B, A, Z]]) % 2
        super().__init__(HX.astype(np.uint8), HZ.astype(np.uint8), name=name, automorphisms=automorphisms)

    @property
    def nG(self) -> int:
        """size of the group G"""
        return self.G[0] * self.G[1] * self.G[2]

    def coords(self, q: int) -> Tuple[int, Tuple[int, int, int]]:
        """(sector, (i, j, k)) of qubit q"""
        s, g = divmod(q, self.nG)
        l, m, n = self.G
        i, rest = divmod(g, m * n)
        j, k = divmod(rest, n)
        return s, (i, j, k)

    def index(self, s: int, g) -> int:
        """qubit index of sector s and group element g = (i, j, k)"""
        return s * self.nG + gidx(self.G, g)

    def qubit_name(self, q: int) -> str:
        s, (i, j, k) = self.coords(q)
        return "%s(%d,%d,%d)" % (SECTORS[s], i, j, k)

    def check_name(self, typ: str, r: int) -> str:
        """display name of check row r: "XI(i,j,k)" … "XIV(...)" and "ZI(...)" … "ZIV(...)" by block row of
        H_X / H_Z (four blocks of |G| rows each) and group element"""
        if typ not in ("X", "Z"):
            raise ValueError("typ must be 'X' or 'Z'")
        blk, g = divmod(int(r), self.nG)
        _, (i, j, k) = self.coords(g)
        return "%s%s(%d,%d,%d)" % (typ, SECTORS[blk], i, j, k)

    def translation(self, t) -> np.ndarray:
        """translation by t in G on all six sectors (an automorphism of every quadcycle code: all blocks commute
        with the regular representation)"""
        perm = np.zeros(6 * self.nG, np.int64)
        for s in range(6):
            for g in gelems(self.G):
                perm[self.index(s, g)] = self.index(s, (g[0] + t[0], g[1] + t[1], g[2] + t[2]))
        return perm

    def spec(self) -> dict:
        return {"type": "quadcycle", "G": list(self.G), "a": [list(t) for t in self.a], "b": [list(t) for t in self.b],
                "c": [list(t) for t in self.c], "d": [list(t) for t in self.d], "name": self.name}

    def known_automorphisms(self) -> list:
        """user-supplied automorphisms, else the nauty Tanner-graph group (``symmetry.host_group``)"""
        from ..symmetry import host_group
        return host_group(self)
