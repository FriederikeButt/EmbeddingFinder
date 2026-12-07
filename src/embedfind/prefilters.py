"""Quick exact checks that save search time.  Each returns a dict with ``fires`` (True = no solution
can exist, so the search is skipped), the name, and the reason.

Scope: embedfind tries to FIND embeddings within a budget; it does not prove that none
exist.  These checks only avoid wasted search: ``size`` and ``distance_cap`` reject the input (ValueError in
find_embedding); ``c3_strict`` skips a region or instance.

Checks:
  size           m n_Q <= n.
  distance_cap   esc_Z <= min weight of an inner Z-logical (any detector restricts to Q_X on S, so an inner logical
                 inside S is undetected and flips its target); mirror for X.  Fires if d_Z(Q) < d or d_X(Q) < d.
  c3_strict      for a fixed region S and inner codes where N1 forces full lifts (InnerCode.full_lift): every
                 operator of ker H (other type) supported in S must be orthogonal to Q on S.  Per copy region.
Instance-level (symmetric ansatz) filters live in embedfind.symmetry (sigma_fits, translation obstruction).
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np

from . import gf2

__all__ = ["size", "distance_cap", "c3_strict", "run_all"]


def size(host, inner, m: int) -> dict:
    ok = m * inner.n <= host.n
    return dict(name="size", fires=not ok, reason="m n_Q = %d > n = %d" % (m * inner.n, host.n) if not ok
                else "")


def distance_cap(inner, d: int) -> dict:
    dX, dZ = inner.distances if getattr(inner, "distances", None) else inner.exact_distance()
    fires = dZ < d or dX < d
    return dict(name="distance_cap", fires=bool(fires), d_X=dX, d_Z=dZ,
                reason=("inner %s has (d_X, d_Z) = (%d, %d) < %d: an inner logical inside S is never detected"
                        % (inner.name, dX, dZ, d)) if fires else "")


def c3_strict(host, inner, region: Sequence[int]) -> dict:
    """for ONE copy region (positions in order); only meaningful if inner.full_lift has a True entry"""
    region = list(region)
    bad = []
    for side, flag, Hk, Q in (("X", inner.full_lift[0], host.HX, inner.QX), ("Z", inner.full_lift[1], host.HZ,
                                                                             inner.QZ)):
        if not flag:
            continue
        U = gf2.nullspace(Hk[:, region])
        if len(U) and ((U.astype(np.int64) @ Q.T.astype(np.int64)) % 2).any():
            bad.append(side)
    return dict(name="c3_strict", fires=bool(bad), sides=bad,
                reason="an operator of ker H inside S overlaps Q oddly (%s side)" % ",".join(bad) if bad else "")


def run_all(host, inner, m: int, d: int, regions: Optional[List[Sequence[int]]] = None) -> List[dict]:
    out = [size(host, inner, m), distance_cap(inner, d)]
    for r in regions or []:
        out.append(c3_strict(host, inner, r))
    return out
