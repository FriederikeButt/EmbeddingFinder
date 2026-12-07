"""Catalog of built-in host codes, with published parameters.

Sources:
  BB hosts: Bravyi et al. arXiv:2308.07915 Table 3; bb98 from Wang & Mueller arXiv:2408.10001 Table 1.
  [[48,6,6]] self-dual hosts sd48a-e: B = A^T (negated terms), terms given as index u*8 + v.
  Tricycle hosts: Menon et al. arXiv:2508.10714 Table II and arXiv:2610.10731.
  Hosts for d >= 4: toric colour codes tcc6 [[72,4,8]], tcc9 [[162,4,12]] (l = m = L, A = 1 + x + y,
  B = 1 + x^(L-1) + y^(L-1)); cp70 [[70,6,8]] (l = 5, m = 7, A = 1 + xy + y^5, B = 1 + xy + x^2 y^5);
  weight-8 self-dual BB hosts ``sdbb(l, m, terms)`` (terms = index u*m + v, A = sum x^u y^v, B = A^T): r381 [[78,6,8]]
  (3, 13, 0 1 16 20), sd66 [[66,6,8]] (3, 11, 0 1 13 17), sd80 [[80,10,8]] (4, 10, 0 1 10 13), sd96 [[96,12,8]]
  (4, 12, 0 1 3 13).
  Quadcycle hosts: Menon et al. arXiv:2610.10731 Table 2: q54 [[54,6,6]], q72 [[72,6,8]] (d_X = d_Z, exact by SAT).
Published distances are quoted from those sources; the tests check n and k exactly (and d for the small hosts, slow).
"""
from __future__ import annotations

from typing import Optional, Dict, Tuple

from .bb import BBCode
from .quadcycle import QuadcycleCode
from .tricycle import TricycleCode

__all__ = ["BB_HOSTS", "SD48_HOSTS", "SDBB_HOSTS", "TRICYCLE_HOSTS", "PUBLISHED", "bb", "bb72", "gross", "bb144",
           "bb90", "bb108", "bb98", "bb288", "sd48", "sdbb", "tcc", "tcc6", "tcc9", "cp70", "r381", "sd66", "sd80", "sd96",
           "tricycle", "quadcycle", "QUADCYCLE_HOSTS", "q54", "q72", "host", "names"]

# name: (l, m, A, B)
BB_HOSTS: Dict[str, tuple] = {
    "bb72": (6, 6, ((3, 0), (0, 1), (0, 2)), ((0, 3), (1, 0), (2, 0))),
    "bb90": (15, 3, ((9, 0), (0, 1), (0, 2)), ((0, 0), (2, 0), (7, 0))),
    "bb108": (9, 6, ((3, 0), (0, 1), (0, 2)), ((0, 3), (1, 0), (2, 0))),
    "bb144": (12, 6, ((3, 0), (0, 1), (0, 2)), ((0, 3), (1, 0), (2, 0))),
    "bb98": (7, 7, ((3, 0), (0, 5), (0, 6)), ((0, 2), (3, 0), (5, 0))),
    "bb288": (12, 12, ((3, 0), (0, 2), (0, 7)), ((0, 3), (1, 0), (2, 0))),
    "tcc6": (6, 6, ((0, 0), (1, 0), (0, 1)), ((0, 0), (5, 0), (0, 5))),
    "tcc9": (9, 9, ((0, 0), (1, 0), (0, 1)), ((0, 0), (8, 0), (0, 8))),
    "cp70": (5, 7, ((0, 0), (1, 1), (0, 5)), ((0, 0), (1, 1), (2, 5))),
}

# weight-8 self-dual BB hosts (d = 8): name: (l, m, terms as index u*m + v); B = A^T
SDBB_HOSTS: Dict[str, tuple] = {
    "r381": (3, 13, (0, 1, 16, 20)),
    "sd66": (3, 11, (0, 1, 13, 17)),
    "sd80": (4, 10, (0, 1, 10, 13)),
    "sd96": (4, 12, (0, 1, 3, 13)),
}

# [[48,6,6]] weight-8 self-dual hosts: letter: terms (index u*8 + v), l = 3, m = 8
SD48_HOSTS: Dict[str, Tuple[int, ...]] = {
    "a": (0, 1, 2, 11), "b": (0, 1, 3, 10), "c": (0, 1, 8, 14), "d": (0, 1, 10, 12), "e": (0, 1, 11, 13),
}

TRICYCLE_HOSTS: Dict[str, dict] = {
    "tri27": dict(G=(3, 3, 1), a=[(0, 0, 0), (1, 0, 0)], b=[(0, 0, 0), (0, 1, 0)], c=[(1, 0, 0), (0, 1, 0)]),
    "tri36": dict(G=(3, 4, 1), a=[(0, 0, 0), (1, 1, 0)], b=[(0, 0, 0), (0, 1, 0)], c=[(1, 0, 0), (0, 1, 0)]),
    "tri81": dict(G=(3, 9, 1), a=[(0, 0, 0), (0, 1, 0)], b=[(1, 0, 0), (0, 2, 0)], c=[(2, 0, 0), (0, 2, 0)]),
    "tri114": dict(G=(2, 19, 1), a=[(1, 0, 0), (0, 2, 0)], b=[(1, 0, 0), (0, 3, 0)], c=[(1, 0, 0), (0, 5, 0)]),
    "tri48": dict(G=(2, 2, 4), a=[(0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 2)], b=[(0, 1, 2), (0, 1, 3)],
                  c=[(0, 1, 0), (1, 1, 1)]),
    "tri84": dict(G=(2, 2, 7), a=[(0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 2)], b=[(0, 0, 3), (1, 0, 4)],
                  c=[(0, 1, 0), (0, 1, 4)]),
    "tri108": dict(G=(3, 3, 4), a=[(1, 0, 0), (0, 0, 2), (0, 1, 1), (2, 1, 3)], b=[(0, 2, 1), (2, 1, 3)],
                   c=[(2, 0, 0), (2, 1, 2)]),
    "tri108k12": dict(G=(3, 3, 4), a=[(0, 0, 1), (1, 0, 3), (1, 1, 2), (2, 1, 0)],
                      b=[(0, 2, 0), (0, 2, 3), (1, 2, 1), (1, 2, 2)], c=[(0, 0, 1), (1, 1, 3)]),
    "tri108k15": dict(G=(3, 3, 4), a=[(0, 1, 0), (0, 2, 1), (1, 1, 3), (2, 2, 2)],
                      b=[(0, 0, 2), (1, 1, 0), (1, 2, 1), (2, 0, 3)], c=[(0, 1, 3), (0, 2, 1), (2, 0, 0), (2, 2, 2)]),
}

QUADCYCLE_HOSTS: Dict[str, dict] = {
    "q54": dict(G=(3, 3, 1), a=[(0, 0, 0), (1, 0, 0)], b=[(0, 0, 0), (0, 1, 0)], c=[(1, 0, 0), (0, 1, 0)],
                d=[(0, 0, 0), (1, 1, 0)]),
    "q72": dict(G=(3, 4, 1), a=[(0, 0, 0), (1, 1, 0)], b=[(0, 0, 0), (0, 1, 0)], c=[(1, 0, 0), (0, 1, 0)],
                d=[(0, 0, 0), (1, 0, 0), (2, 0, 0), (0, 2, 0)]),
}

# published parameters: BB / sd48 (n, k, d); tricycle (n, k, d_X, d_Z)
PUBLISHED: Dict[str, tuple] = {
    "bb72": (72, 12, 6), "bb90": (90, 8, 10), "bb108": (108, 8, 10), "bb144": (144, 12, 12), "bb98": (98, 6, 12),
    "bb288": (288, 12, 18),
    "tcc6": (72, 4, 8), "tcc9": (162, 4, 12), "cp70": (70, 6, 8),
    "r381": (78, 6, 8), "sd66": (66, 6, 8), "sd80": (80, 10, 8), "sd96": (96, 12, 8),
    **{"sd48" + x: (48, 6, 6) for x in SD48_HOSTS},
    "tri27": (27, 3, 6, 3), "tri36": (36, 3, 8, 4), "tri81": (81, 3, 15, 5), "tri114": (114, 3, 19, 6),
    "tri48": (48, 6, 8, 4), "tri84": (84, 6, 12, 5), "tri108": (108, 6, 12, 6), "tri108k12": (108, 12, 6, 4),
    "tri108k15": (108, 15, 12, 6),
    "q54": (54, 6, 6, 6), "q72": (72, 6, 8, 8),
}


def bb(name: str, naming: Optional[str] = None) -> BBCode:
    """BB-family host by catalogue name (bb72, bb90, bb108, bb144 / gross, bb98, bb288, tcc6, tcc9, cp70, r381,
    sd66, sd80, sd96, sd48a–e).  ``naming``: default "paper" for bb72, "standard" (Bravyi et al.) otherwise."""
    if naming is None:
        naming = "paper" if name == "bb72" else "standard"
    if name == "gross":
        name = "bb144"
    if name.startswith("sd48"):
        return sd48(name[4:] or "e", naming=naming)
    if name in SDBB_HOSTS:
        l, m, terms = SDBB_HOSTS[name]
        return sdbb(l, m, terms, name=name, naming=naming)
    l, m, A, B = BB_HOSTS[name]
    return BBCode(l, m, A, B, name=name, naming=naming)


def bb72(naming: str = "paper") -> BBCode:
    """[[72,12,6]], l = m = 6, A = x^3 + y + y^2, B = y^3 + x + x^2 (Bravyi et al.).  Qubit names by default in the
    form a = 1 + x + x^-1 y^3, b = 1 + y + x^3 y^-1 (``naming="paper"``); ``naming="standard"`` gives Bravyi's names."""
    return bb("bb72", naming)


def gross(naming: str = "standard") -> BBCode:
    """gross code [[144,12,12]], l = 12, m = 6, same polynomials as bb72"""
    return bb("bb144", naming)


bb144 = gross


def bb90(naming: str = "standard") -> BBCode:
    """BB code [[90,8,10]]"""
    return bb("bb90", naming)


def bb108(naming: str = "standard") -> BBCode:
    """BB code [[108,8,10]]"""
    return bb("bb108", naming)


def bb98(naming: str = "standard") -> BBCode:
    """BB code [[98,6,12]] (Wang & Mueller, arXiv:2408.10001)"""
    return bb("bb98", naming)


def bb288(naming: str = "standard") -> BBCode:
    """BB code [[288,12,18]]"""
    return bb("bb288", naming)


def sd48(letter: str = "e", naming: str = "standard") -> BBCode:
    """[[48,6,6]] self-dual weight-8 BB host sd48<letter>: l = 3, m = 8, A = sum of x^u y^v over the terms u*8 + v,
    B = A^T (negated terms), so H_X = H_Z.  sd48e: A = 1 + y + x y^3 + x y^5."""
    terms = SD48_HOSTS[letter]
    l, m = 3, 8
    A = tuple((t // m, t % m) for t in terms)
    B = tuple(((-u) % l, (-v) % m) for u, v in A)
    return BBCode(l, m, A, B, name="sd48" + letter, naming=naming)


def sdbb(l: int, m: int, terms, name=None, naming: str = "standard") -> BBCode:
    """self-dual BB host: A = sum of x^u y^v over terms t = u*m + v, B = A^T (negated exponents), so H_X = H_Z."""
    A = tuple((int(t) // m, int(t) % m) for t in terms)
    B = tuple(((-u) % l, (-v) % m) for u, v in A)
    return BBCode(l, m, A, B, name=name or "sdbb_%d_%d_%s" % (l, m, "_".join(str(int(t)) for t in terms)),
                  naming=naming)


def tcc(L: int, naming: str = "standard") -> BBCode:
    """toric colour code as a self-dual BB code: l = m = L, A = 1 + x + y, B = A^T (tlib.register_hosts)"""
    name = "tcc%d" % L
    if name in BB_HOSTS:
        return bb(name, naming)
    return BBCode(L, L, ((0, 0), (1, 0), (0, 1)), ((0, 0), (L - 1, 0), (0, L - 1)), name=name, naming=naming)


def tcc6(naming: str = "standard") -> BBCode:
    """toric colour code [[72,4,8]]"""
    return bb("tcc6", naming)


def tcc9(naming: str = "standard") -> BBCode:
    """toric colour code [[162,4,12]]"""
    return bb("tcc9", naming)


def cp70(naming: str = "standard") -> BBCode:
    """[[70,6,8]], l = 5, m = 7, A = 1 + xy + y^5, B = 1 + xy + x^2 y^5"""
    return bb("cp70", naming)


def r381(naming: str = "standard") -> BBCode:
    """[[78,6,8]] weight-8 self-dual BB, l = 3, m = 13, terms 0 1 16 20"""
    return bb("r381", naming)


def sd66(naming: str = "standard") -> BBCode:
    """[[66,6,8]] weight-8 self-dual BB code, l = 3, m = 11, terms 0 1 13 17 (H_X = H_Z)"""
    return bb("sd66", naming)


def sd80(naming: str = "standard") -> BBCode:
    """[[80,10,8]] weight-8 self-dual BB code, l = 4, m = 10, terms 0 1 10 13 (H_X = H_Z)"""
    return bb("sd80", naming)


def sd96(naming: str = "standard") -> BBCode:
    """[[96,12,8]] weight-8 self-dual BB code, l = 4, m = 12, terms 0 1 3 13 (H_X = H_Z)"""
    return bb("sd96", naming)


def tricycle(name: str) -> TricycleCode:
    """tricycle host by catalogue name: tri27, tri36, tri81, tri114, tri48, tri84, tri108, tri108k12, tri108k15"""
    d = TRICYCLE_HOSTS[name]
    return TricycleCode(d["G"], d["a"], d["b"], d["c"], name=name)


def quadcycle(name: str) -> QuadcycleCode:
    """quadcycle host by catalogue name: q54, q72"""
    d = QUADCYCLE_HOSTS[name]
    return QuadcycleCode(d["G"], d["a"], d["b"], d["c"], d["d"], name=name)


def q54() -> QuadcycleCode:
    """quadcycle code [[54,6,6]] (Menon et al., arXiv:2610.10731)"""
    return quadcycle("q54")


def q72() -> QuadcycleCode:
    """quadcycle code [[72,6,8]] (Menon et al., arXiv:2610.10731)"""
    return quadcycle("q72")


def host(name: str):
    """any catalogue host by name, e.g. ``host("bb72")``; see :func:`names`"""
    if name in QUADCYCLE_HOSTS:
        return quadcycle(name)
    if name in TRICYCLE_HOSTS:
        return tricycle(name)
    return bb(name)


def names():
    """names of all catalogue hosts (for :func:`host`); parameters in ``PUBLISHED``"""
    return list(BB_HOSTS) + list(SDBB_HOSTS) + ["sd48" + x for x in SD48_HOSTS] + list(TRICYCLE_HOSTS) + list(QUADCYCLE_HOSTS)
