"""Tricycle codes (three-block abelian group-algebra codes; Menon et al., arXiv:2508.10714, eq. (1) and App. A).

Convention (source ``tricycle/common_tri.py``, unchanged):
  G = Z_l x Z_m x Z_n, element (i, j, k) <-> index (i*m + j)*n + k, n_G = |G|.
  regmat(a): column β has a one at row g + β for every monomial g of a  (B_G(a) of the paper).
  H_X = [A^T | B^T | C^T]                       (n_G rows)
  H_Z = [[C, 0, A], [0, C, B], [B, A, 0]]      (3 n_G rows)
  qubit index s*n_G + g, sector s in {0, 1, 2} (paper: I, II, III).
Sign convention (read from regmat; asserted in the tests): X check α acts on sector-I qubit α + g for each term g of a,
because A^T[α, β] = A[β, α] = 1 iff β = g + α.  This is the opposite sign of the BB internal convention (X check γ on
L(γ - t)).
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np

from .base import Code

__all__ = ["TricycleCode", "regmat"]

SECTORS = ("I", "II", "III")
Terms3 = Tuple[Tuple[int, int, int], ...]


def gidx(G, g) -> int:
    l, m, n = G
    return ((g[0] % l) * m + g[1] % m) * n + g[2] % n


def gelems(G):
    l, m, n = G
    return [(i, j, k) for i in range(l) for j in range(m) for k in range(n)]


def regmat(G, terms) -> np.ndarray:
    nG = G[0] * G[1] * G[2]
    M = np.zeros((nG, nG), np.uint8)
    for beta in gelems(G):
        for g in terms:
            M[gidx(G, (g[0] + beta[0], g[1] + beta[1], g[2] + beta[2])), gidx(G, beta)] ^= 1
    return M


class TricycleCode(Code):
    """Tricycle code (Menon et al., arXiv:2508.10714): three sectors of |G| qubits each.

    Parameters
    ----------
    G : (l, m) or (l, m, n)
        The abelian group Z_l × Z_m × Z_n.
    a, b, c : list of group elements
        The three group-algebra elements, each a list of (i, j, k) tuples.
    name : str, optional
    automorphisms : list of Automorphism, optional

    Qubit q = s·|G| + g is named "I(i,j,k)", "II(...)" or "III(...)" by its sector s and group element g.
    """
    kind = "tricycle"

    def __init__(self, G: Sequence[int], a: Sequence[Sequence[int]], b: Sequence[Sequence[int]],
                 c: Sequence[Sequence[int]], name: Optional[str] = None, automorphisms=None):
        G = tuple(int(t) for t in G)
        if len(G) == 2:
            G = G + (1,)
        self.G = G
        norm = lambda T: tuple(tuple(int(t[i]) % G[i] if i < len(t) else 0 for i in range(3)) for t in T)
        self.a, self.b, self.c = norm(a), norm(b), norm(c)
        A, B, C = (regmat(G, T) for T in (self.a, self.b, self.c))
        nG = A.shape[0]
        Z = np.zeros((nG, nG), np.uint8)
        HX = np.hstack([A.T, B.T, C.T]) % 2
        HZ = np.vstack([np.hstack([C, Z, A]), np.hstack([Z, C, B]), np.hstack([B, A, Z])]) % 2
        super().__init__(HX, HZ, name=name, automorphisms=automorphisms)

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
        """display name of check row r: X checks "X(i,j,k)" (one block of rows, H_X = [Aᵀ | Bᵀ | Cᵀ]); Z checks
        "ZI(i,j,k)", "ZII(...)", "ZIII(...)" by block row of H_Z and group element"""
        if typ not in ("X", "Z"):
            raise ValueError("typ must be 'X' or 'Z'")
        blk, g = divmod(int(r), self.nG)
        _, (i, j, k) = self.coords(g)
        return "%s%s(%d,%d,%d)" % (typ, "" if typ == "X" else SECTORS[blk], i, j, k)

    def translation(self, t) -> np.ndarray:
        """translation by t in G on all three sectors (an automorphism of every tricycle code)"""
        perm = np.zeros(3 * self.nG, np.int64)
        for s in range(3):
            for g in gelems(self.G):
                perm[self.index(s, g)] = self.index(s, (g[0] + t[0], g[1] + t[1], g[2] + t[2]))
        return perm

    def spec(self) -> dict:
        return {"type": "tricycle", "G": list(self.G), "a": [list(t) for t in self.a], "b": [list(t) for t in self.b],
                "c": [list(t) for t in self.c], "name": self.name}

    def known_automorphisms(self) -> list:
        """user-supplied automorphisms, else the stored Tanner group (catalog hosts) or the translations"""
        from ..symmetry import host_group
        return host_group(self)
