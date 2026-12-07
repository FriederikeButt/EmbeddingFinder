"""Bivariate bicycle (BB) codes (Bravyi et al., arXiv:2308.07915) with an INTERNAL index convention.

Group G = Z_l x Z_m, element (a, b) <-> index m*a + b.  Polynomials A, B are given as exponent pairs (a, b) of x^a y^b,
exactly as in Bravyi et al. (e.g. BB72: A = x^3 + y + y^2 -> ((3,0),(0,1),(0,2))).

INTERNAL indices (used for all matrices, files and results):
  qubit L(a,b) = m*a + b, R(a,b) = l*m + m*a + b;  check (a,b) = row m*a + b.
  shift(a, b) has S[(i+a, j+b), (i, j)] = 1, i.e. it is the TRANSPOSE of Bravyi's monomial x^a y^b.
  H_X = [A | B], H_Z = [B^T | A^T]  (A = sum of shifts over the terms of the polynomial).
  Hence internal X check γ acts on L(γ - t), t in A, and R(γ - t), t in B; internal Z check γ on L(γ + t), t in B,
  and R(γ + t), t in A.
STANDARD names (Bravyi et al.; X check (a,b) on L: x^a y^b A, on R: x^a y^b B; Z check (a,b) on L: x^a y^b B(x^-1, y^-1),
on R: x^a y^b A(x^-1, y^-1)) are obtained by internal (a,b) -> standard (-a mod l, -b mod m) for every qubit and check
(L/R and X/Z unchanged).  ``std_matrices`` builds Bravyi's matrices directly and the tests check that the relabelling
maps one onto the other row by row and column by column.
PAPER names (BB72 only, the default for ``hosts.bb72()``): the same code written with a = 1 + x + x^-1 y^3,
b = 1 + y + x^3 y^-1 (Liang et al., PRX Quantum 2025), origin chosen so that L00..L55 and R00..R55 read row by row in
the figure.  Standard R(i, j) -> L(i-2, j-1), standard L(i, j) -> R(i-1, j-2) (mod 6).  X check (i, j) acts on L at
(i, j) + {(0,0), (1,0), (-1,3)} and R at (i, j) + {(0,0), (0,1), (3,-1)}; Z check (i, j) on L at (i, j) - {(0,0), (0,1),
(3,-1)} and R at (i, j) - {(0,0), (1,0), (-1,3)}.
"""
from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np

from .base import Code

__all__ = ["BBCode", "shift", "poly_matrix"]

Terms = Tuple[Tuple[int, int], ...]
NAMINGS = ("standard", "internal", "paper")
BB72_TERMS = (frozenset({(3, 0), (0, 1), (0, 2)}), frozenset({(0, 3), (1, 0), (2, 0)}))
PAPER_A, PAPER_B = ((0, 0), (1, 0), (-1, 3)), ((0, 0), (0, 1), (3, -1))   # a = 1 + x + x^-1 y^3, b = 1 + y + x^3 y^-1


def shift(l: int, m: int, a: int, b: int) -> np.ndarray:
    """Internal shift: S[((i+a) % l)*m + (j+b) % m, i*m + j] = 1."""
    S = np.zeros((l * m, l * m), dtype=np.uint8)
    for i in range(l):
        for j in range(m):
            S[((i + a) % l) * m + (j + b) % m, i * m + j] = 1
    return S


def poly_matrix(l: int, m: int, terms: Sequence[Tuple[int, int]]) -> np.ndarray:
    M = np.zeros((l * m, l * m), dtype=np.uint8)
    for a, b in terms:
        M ^= shift(l, m, a, b)
    return M


def _norm_terms(l, m, terms) -> Terms:
    return tuple((int(a) % l, int(b) % m) for a, b in terms)


class BBCode(Code):
    """Bivariate bicycle (BB) code (Bravyi et al., arXiv:2308.07915): H_X = [A | B], H_Z = [Bᵀ | Aᵀ].

    Parameters
    ----------
    l, m : int
        The group Z_l × Z_m.
    A, B : list of (int, int)
        The polynomials as exponent pairs (a, b) of x^a y^b, as in Bravyi et al. Example (BB72):
        A = x³ + y + y² → ``[(3, 0), (0, 1), (0, 2)]``, B = y³ + x + x² → ``[(0, 3), (1, 0), (2, 0)]``.
    name : str, optional
    naming : {"standard", "internal", "paper"}, default "standard"
        Qubit names: "standard" follows Bravyi et al. (``L(a,b)``, ``R(a,b)``); "internal" uses the index
        convention of the matrices; "paper" (BB72 only) writes BB72 with a = 1 + x + x⁻¹y³, b = 1 + y + x³y⁻¹,
        names L00..L55, R00..R55 in reading order of the figure (see the module docstring).
    automorphisms : list of Automorphism, optional

    Examples
    --------
    >>> h = BBCode(6, 6, [(3, 0), (0, 1), (0, 2)], [(0, 3), (1, 0), (2, 0)], name="bb72")
    >>> h.n, h.k
    (72, 12)
    """

    kind = "bb"

    def __init__(self, l: int, m: int, A: Sequence[Tuple[int, int]], B: Sequence[Tuple[int, int]],
                 name: Optional[str] = None, naming: str = "standard", automorphisms=None):
        if naming not in NAMINGS:
            raise ValueError("naming must be 'standard', 'internal' or 'paper'")
        self.l, self.m = int(l), int(m)
        self.A, self.B = _norm_terms(l, m, A), _norm_terms(l, m, B)
        if naming == "paper" and not self.is_bb72():
            raise ValueError("naming 'paper' is defined for BB72 only (l = m = 6, A = x^3 + y + y^2, B = y^3 + x + x^2)")
        self.naming = naming
        Am, Bm = poly_matrix(self.l, self.m, self.A), poly_matrix(self.l, self.m, self.B)
        HX = np.hstack([Am, Bm])
        HZ = np.hstack([Bm.T, Am.T])
        super().__init__(HX, HZ, name=name, automorphisms=automorphisms)

    @classmethod
    def from_polynomials(cls, l, m, A, B, name=None, **kw) -> "BBCode":
        """same as the constructor"""
        return cls(l, m, A, B, name=name, **kw)

    # ------------------------------------------------------------------ index conventions
    @property
    def nG(self) -> int:
        """size of the group G"""
        return self.l * self.m

    def coords(self, q: int) -> Tuple[str, Tuple[int, int]]:
        """internal ('L'|'R', (a, b)) of qubit q"""
        side = "L" if q < self.nG else "R"
        return side, divmod(q % self.nG, self.m)

    def index(self, side: str, a: int, b: int) -> int:
        """internal qubit index of internal coordinates"""
        return (0 if side == "L" else self.nG) + (a % self.l) * self.m + (b % self.m)

    def std_coords(self, q: int) -> Tuple[str, Tuple[int, int]]:
        """standard ('L'|'R', (a, b)) of internal qubit q"""
        side, (a, b) = self.coords(q)
        return side, ((-a) % self.l, (-b) % self.m)

    def std_index(self, q: int) -> int:
        """column of internal qubit q in ``std_matrices()``"""
        side, (a, b) = self.std_coords(q)
        return self.index(side, a, b)

    def std_check_index(self, r: int) -> int:
        """row of internal check r in ``std_matrices()``"""
        a, b = divmod(r, self.m)
        return ((-a) % self.l) * self.m + (-b) % self.m

    def _fmt(self, side: str, a: int, b: int) -> str:
        if self.l <= 10 and self.m <= 10:
            return "%s%d%d" % (side, a, b)
        return "%s(%d,%d)" % (side, a, b)

    def is_bb72(self) -> bool:
        """True if this is BB72 (l = m = 6, A = x^3 + y + y^2, B = y^3 + x + x^2), the host of the 'paper' naming"""
        return (self.l, self.m) == (6, 6) and (frozenset(self.A), frozenset(self.B)) == BB72_TERMS

    def paper_coords(self, q: int) -> Tuple[str, Tuple[int, int]]:
        """paper-naming ('L'|'R', (i, j)) of internal qubit q (BB72 only)"""
        side, (a, b) = self.std_coords(q)
        if side == "R":
            return "L", ((a - 2) % 6, (b - 1) % 6)
        return "R", ((a - 1) % 6, (b - 2) % 6)

    def paper_check_coords(self, typ: str, r: int) -> Tuple[int, int]:
        """paper-naming (i, j) of check row r of type ``typ`` (BB72 only): the (i, j) whose paper support it has"""
        if getattr(self, "_paper_checks", None) is None:
            cc = {}
            for t, H, (pl, pr), sg in (("X", self.HX, (PAPER_A, PAPER_B), 1), ("Z", self.HZ, (PAPER_B, PAPER_A), -1)):
                where = {}
                for i in range(6):
                    for j in range(6):
                        sup = frozenset([("L", ((i + sg * u) % 6, (j + sg * v) % 6)) for u, v in pl]
                                        + [("R", ((i + sg * u) % 6, (j + sg * v) % 6)) for u, v in pr])
                        where[sup] = (i, j)
                for row in range(H.shape[0]):
                    sup = frozenset(self.paper_coords(int(q)) for q in np.flatnonzero(H[row]))
                    cc[(t, row)] = where[sup]
            self._paper_checks = cc
        return self._paper_checks[(typ, int(r))]

    def qubit_name(self, q: int, naming: Optional[str] = None) -> str:
        """e.g. BB72 internal q = 5 (L05) -> standard 'L01'.  Names are 'Lij' if l, m <= 10, else 'L(i,j)'."""
        naming = naming or self.naming
        if naming == "paper":
            side, (a, b) = self.paper_coords(q)
        else:
            side, (a, b) = self.std_coords(q) if naming == "standard" else self.coords(q)
        return self._fmt(side, a, b)

    def check_name(self, typ: str, r: int, naming: Optional[str] = None) -> str:
        """display name of check row r of type ``typ`` ('X' or 'Z')"""
        naming = naming or self.naming
        if naming == "paper":
            return self._fmt(typ, *self.paper_check_coords(typ, r))
        a, b = divmod(r, self.m)
        if naming == "standard":
            a, b = (-a) % self.l, (-b) % self.m
        return self._fmt(typ, a, b)

    def qubit_from_name(self, s: str, naming: Optional[str] = None) -> int:
        """inverse of ``qubit_name``"""
        naming = naming or self.naming
        side = s[0]
        if side not in "LR":
            raise ValueError(s)
        body = s[1:]
        if body.startswith("("):
            a, b = (int(t) for t in body.strip("()").split(","))
        else:
            if len(body) != 2:
                raise ValueError(s)
            a, b = int(body[0]), int(body[1])
        if naming == "paper":                     # back to standard coordinates, then as "standard"
            side, a, b = ("R", a + 2, b + 1) if side == "L" else ("L", a + 1, b + 2)
            naming = "standard"
        if naming == "standard":
            a, b = -a, -b
        return self.index(side, a, b)

    def std_matrices(self) -> Tuple[np.ndarray, np.ndarray]:
        """(H_X, H_Z) built directly from Bravyi's definition: x = S_l (x) I_m, y = I_l (x) S_m, S[i, i+1] = 1,
        A = A(x, y), B = B(x, y), H_X = [A|B], H_Z = [B^T|A^T]; row/column (a, b) = m*a + b."""
        l, m = self.l, self.m
        Sl = np.roll(np.eye(l, dtype=np.int64), 1, axis=1)
        Sm = np.roll(np.eye(m, dtype=np.int64), 1, axis=1)
        x, y = np.kron(Sl, np.eye(m, dtype=np.int64)), np.kron(np.eye(l, dtype=np.int64), Sm)
        mp = lambda e: np.linalg.matrix_power(x, e[0]) @ np.linalg.matrix_power(y, e[1])
        A = sum(mp(e) for e in self.A) % 2
        B = sum(mp(e) for e in self.B) % 2
        return (np.hstack([A, B]) % 2).astype(np.uint8), (np.hstack([B.T, A.T]) % 2).astype(np.uint8)

    def std_support(self, typ: str, a: int, b: int):
        """standard names of the support of standard check typ(a, b) from polynomial arithmetic alone"""
        sg = 1 if typ == "X" else -1
        pl, pr = (self.A, self.B) if typ == "X" else (self.B, self.A)
        L = [self._fmt("L", (a + sg * e0) % self.l, (b + sg * e1) % self.m) for e0, e1 in pl]
        R = [self._fmt("R", (a + sg * e0) % self.l, (b + sg * e1) % self.m) for e0, e1 in pr]
        return sorted(L + R)

    def spec(self) -> dict:
        return {"type": "bb", "l": self.l, "m": self.m, "A": [list(t) for t in self.A], "B": [list(t) for t in self.B],
                "name": self.name}

    def known_automorphisms(self) -> list:
        """user-supplied automorphisms, else the BB affine family (embedfind.symmetry.bb_affine_family)"""
        from ..symmetry import host_group
        return host_group(self)
