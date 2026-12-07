"""Plain-language definitions of host codes for the GUI (no streamlit; unit-tested).

``definition(host)`` returns Markdown: the family, the group and polynomials, the check matrices, how qubits and checks
are named and which qubits each check acts on.  The support rules are produced by ``support_rule`` and the tests check,
for every catalogue host and every check, that the rule gives exactly the row of H_X / H_Z.
"""
from __future__ import annotations

from typing import List, Optional, Set, Tuple

import numpy as np

__all__ = ["definition", "predicted_support", "poly_text"]

_SUP = str.maketrans("0123456789-", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻")
_ROMAN = ("I", "II", "III", "IV", "V", "VI")

# block structure of the check matrices: for each block row, the nonzero blocks as (sector, letter, transposed).
# A transposed block Mᵀ in row α acts on sector qubits α + g (g in m); a plain block M acts on α − g (see regmat).
TRI_X = [[(0, "a", True), (1, "b", True), (2, "c", True)]]
TRI_Z = [[(0, "c", False), (2, "a", False)], [(1, "c", False), (2, "b", False)], [(0, "b", False), (1, "a", False)]]
QUAD_X = [[(0, "c", True), (2, "b", True), (3, "d", True)], [(1, "c", True), (2, "a", True), (4, "d", True)],
          [(0, "a", True), (1, "b", True), (5, "d", True)], [(3, "a", True), (4, "b", True), (5, "c", True)]]
QUAD_Z = [[(0, "b", False), (1, "a", False), (2, "c", False)], [(0, "d", False), (3, "c", False), (5, "a", False)],
          [(1, "d", False), (4, "c", False), (5, "b", False)], [(2, "d", False), (3, "b", False), (4, "a", False)]]


def _mono(exps, var=("x", "y", "z")) -> str:
    s = "".join(v + (str(e).translate(_SUP) if e > 1 else "") for v, e in zip(var, exps) if e)
    return s or "1"


def poly_text(terms, var=("x", "y", "z")) -> str:
    """e.g. ((3, 0), (0, 1), (0, 2)) -> 'x³ + y + y²'"""
    return " + ".join(_mono(t, var) for t in terms)


def _blocks(host):
    if host.kind == "tricycle":
        return TRI_X, TRI_Z
    return QUAD_X, QUAD_Z


def predicted_support(host, typ: str, r: int) -> Set[int]:
    """the qubits that check row r of type typ acts on, by the rule stated in ``definition`` (BB, tricycle,
    quadcycle hosts); used by the tests to check the text against the matrices"""
    kind = getattr(host, "kind", None)
    if kind == "bb" and host.naming == "paper":
        from ..codes.bb import PAPER_A, PAPER_B
        i, j = host.paper_check_coords(typ, r)
        sg = 1 if typ == "X" else -1
        Lp, Rp = (PAPER_A, PAPER_B) if typ == "X" else (PAPER_B, PAPER_A)
        return {host.qubit_from_name("%s%d%d" % (side, (i + sg * u) % 6, (j + sg * v) % 6))
                for side, terms in (("L", Lp), ("R", Rp)) for (u, v) in terms}
    if kind == "bb":
        l, m = host.l, host.m
        a, b = divmod(int(r), m)                                # internal check coordinates
        std = host.naming == "standard"
        if std:                                                 # standard rule on standard coordinates
            a, b = (-a) % l, (-b) % m
            sgn = 1 if typ == "X" else -1
        else:
            sgn = -1 if typ == "X" else 1
        Lp, Rp = (host.A, host.B) if typ == "X" else (host.B, host.A)
        out = set()
        for side, terms in (("L", Lp), ("R", Rp)):
            for (u, v) in terms:
                c = ((a + sgn * u) % l, (b + sgn * v) % m)
                if std:                                         # back to internal indices
                    c = ((-c[0]) % l, (-c[1]) % m)
                out.add(host.index(side, *c))
        return out
    if kind in ("tricycle", "quadcycle"):
        BX, BZ = _blocks(host)
        blk, g = divmod(int(r), host.nG)
        _, al = host.coords(g)
        out = set()
        for (sec, letter, tr) in (BX if typ == "X" else BZ)[blk]:
            for t in getattr(host, letter):
                s = 1 if tr else -1
                out.add(host.index(sec, tuple(al[i] + s * t[i] for i in range(3))))
        return out
    raise ValueError("no rule for host kind %r" % kind)


def _weights(H) -> str:
    w = sorted(set(int(x) for x in H.sum(axis=1)))
    return "weight " + " or ".join(str(x) for x in w)


def _params(host, published) -> str:
    if published is None:
        return "[[%d,%d]] (n, k exact from the matrices; distance not computed)" % (host.n, host.k)
    if len(published) == 3:
        return "[[%d,%d,%d]] (n, k exact from the matrices; d as published)" % (host.n, host.k, published[2])
    return "[[%d,%d]], d_X = %d, d_Z = %d (n, k exact from the matrices; distances as published)" % (
        host.n, host.k, published[2], published[3])


def _bb(host, name, published, family) -> List[str]:
    l, m = host.l, host.m
    lines = [
        "**%s**: %s." % (name, family),
        "- Parameters: %s." % _params(host, published),
        "- Group: monomials x^a y^b with x%s = y%s = 1 (G = Z_%d × Z_%d, %d elements)." % (
            str(l).translate(_SUP), str(m).translate(_SUP), l, m, l * m),
        "- Polynomials: A = %s,  B = %s." % (poly_text(host.A), poly_text(host.B)),
        "- Check matrices: H_X = [A | B], H_Z = [Bᵀ | Aᵀ] (x, y as cyclic shift matrices): %d X checks and %d Z "
        "checks, %s." % (host.HX.shape[0], host.HZ.shape[0], _weights(host.HX)),
    ]
    if host.naming == "paper":
        lines += [
            "- Qubit names: the same code written with a = 1 + x + x⁻¹y³, b = 1 + y + x³y⁻¹ (Liang et al., PRX Quantum "
            "2025); two blocks L and R of 36 qubits, **Lij** and **Rij** = qubit (i, j), read row by row in the figure.",
            "- X check **Xij** acts on the L qubits (i, j) + {(0,0), (1,0), (−1,3)} and the R qubits (i, j) + {(0,0), "
            "(0,1), (3,−1)}; Z check **Zij** on the L qubits (i, j) − {(0,0), (0,1), (3,−1)} and the R qubits (i, j) − "
            "{(0,0), (1,0), (−1,3)} (mod 6).",
        ]
    elif host.naming == "standard":
        lines += [
            "- Qubits: two blocks L and R of %d qubits; **Lab** and **Rab** are the qubits of the monomial x^a y^b "
            "(Bravyi et al.)." % (l * m),
            "- X check **Xab** acts on the L qubits x^a y^b · A and the R qubits x^a y^b · B; Z check **Zab** acts on "
            "the L qubits x^a y^b · B(x⁻¹, y⁻¹) and the R qubits x^a y^b · A(x⁻¹, y⁻¹).",
        ]
    else:
        lines += [
            "- Qubits (internal naming): L(a,b) and R(a,b); X check γ acts on L(γ − t), t ∈ A, and R(γ − t), t ∈ B; "
            "Z check γ on L(γ + t), t ∈ B, and R(γ + t), t ∈ A.",
        ]
    if l > 10 or m > 10:
        lines[-1] += " (Names are written L(a,b), X(a,b) because l or m exceeds 10.)"
    return lines


def _cyc(host, name, published, family) -> List[str]:
    l, m, n = host.G
    var = ("x", "y", "z")
    gens = "x%s = y%s = 1" % (str(l).translate(_SUP), str(m).translate(_SUP))
    if n > 1:
        gens = "x%s = y%s = z%s = 1" % (str(l).translate(_SUP), str(m).translate(_SUP), str(n).translate(_SUP))
    grp = "Z_%d × Z_%d" % (l, m) + (" × Z_%d" % n if n > 1 else "")
    letters = ("a", "b", "c") if host.kind == "tricycle" else ("a", "b", "c", "d")
    polys = ",  ".join("%s = %s" % (t, poly_text(getattr(host, t), var)) for t in letters)
    nsec = 3 if host.kind == "tricycle" else 6
    secs = ", ".join(_ROMAN[:nsec])
    if host.kind == "tricycle":
        mats = "H_X = [Aᵀ | Bᵀ | Cᵀ],  H_Z = [[C, 0, A], [0, C, B], [B, A, 0]]"
    else:
        mats = ("H_X = [[Cᵀ, 0, Bᵀ, Dᵀ, 0, 0], [0, Cᵀ, Aᵀ, 0, Dᵀ, 0], [Aᵀ, Bᵀ, 0, 0, 0, Dᵀ], [0, 0, 0, Aᵀ, Bᵀ, Cᵀ]],  "
                "H_Z = [[B, A, C, 0, 0, 0], [D, 0, 0, C, 0, A], [0, D, 0, 0, C, B], [0, 0, D, B, A, 0]]")
    BX, BZ = _blocks(host)

    def rule(typ, blocks):
        out = []
        for k, row in enumerate(blocks):
            nm = "%s%s(α)" % (typ, "" if (typ == "X" and len(blocks) == 1) else _ROMAN[k])
            parts = ["%s: α %s %s" % (_ROMAN[s], "+" if tr else "−", t) for (s, t, tr) in row]
            out.append("  - **%s** acts on sector %s" % (nm, "; ".join(parts)))
        return out

    lines = [
        "**%s**: %s." % (name, family),
        "- Parameters: %s." % _params(host, published),
        "- Group: G = %s (monomials x^i y^j%s with %s, %d elements); a name ending in (i, j, k) means the "
        "group element x^i y^j z^k%s." % (grp, " z^k" if n > 1 else "", gens, host.nG,
                                          " (k = 0 here)" if n == 1 else ""),
        "- Group-algebra elements: %s; A, B, … are their %d × %d permutation-sum matrices." % (polys, host.nG,
                                                                                            host.nG),
        "- Check matrices: %s: %d X checks and %d Z checks, %s (X) and %s (Z)." % (
            mats, host.HX.shape[0], host.HZ.shape[0], _weights(host.HX), _weights(host.HZ)),
        "- Qubits: %d sectors %s of %d qubits; **II(i,j,k)** is the qubit of x^i y^j z^k in sector II." % (
            nsec, secs, host.nG),
        "- Checks, for α in G. Writing G additively, \"α + a\" is the set of qubits α + g for the terms g of a, "
        "\"α − a\" the set α − g:",
    ] + rule("X", BX) + rule("Z", BZ)
    return lines


def definition(host, name: Optional[str] = None, published: Optional[Tuple] = None, family: str = "") -> str:
    """Markdown definition of a host code (catalogue or custom)."""
    name = name or getattr(host, "name", None) or "host"
    kind = getattr(host, "kind", None)
    if kind == "bb":
        return "\n".join(_bb(host, name, published, family or "bivariate bicycle (BB) code"))
    if kind in ("tricycle", "quadcycle"):
        return "\n".join(_cyc(host, name, published, family or "%s code" % kind))
    return "\n".join([
        "**%s**: CSS code given by its check matrices%s." % (name, (" (" + family + ")") if family else ""),
        "- Parameters: %s." % _params(host, published),
        "- H_X is %d × %d, H_Z is %d × %d (%s for X, %s for Z)." % (
            host.HX.shape[0], host.n, host.HZ.shape[0], host.n, _weights(host.HX), _weights(host.HZ)),
        "- Qubits are named q0 … q%d and checks X0 …, Z0 … by their column and row in the matrices." % (host.n - 1),
    ])


def check_support_text(host, typ: str, r: int) -> str:
    """'X03 (weight 6): L05 R00 ...' for the GUI"""
    H = host.HX if typ == "X" else host.HZ
    qs = np.flatnonzero(H[int(r)])
    return "%s (weight %d): %s" % (host.check_name(typ, int(r)), len(qs), " ".join(host.qubit_name(int(q)) for q in qs))
