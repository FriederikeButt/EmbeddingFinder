"""The detectors of an embedding: which measured operators have a deterministic outcome after the preparation.

Definitions (docs/CONCEPTS.md "Detectors and detector models"; ``verify.Analysis``):
  D_X = F_X ∩ rs H_X   products of host X checks whose outcome is deterministic (they catch Z errors)
  F_X                  fixed group: D_X plus the fixed |+̄⟩ spectator logicals (measured in "checks+spectators")
  Z side mirror (D_Z catches X errors; F_Z adds the fixed |0̄⟩ spectators).
``detectors(emb, "X", model)`` returns a basis of the detector group of the model, split into
  kind "checks"    : elements of D_X, each with the host checks it is the product of,
  kind "spectator" : fixed spectator logicals (model "checks+spectators"; a basis of F_X modulo D_X),
  kind "readout"   : extra readouts (model "checks+readouts").
A basis is not unique.  The returned one has minimum total weight when the group is small (at most 2^16 elements:
all elements are listed and a basis is picked greedily by weight, which is optimal for bases); spectators are chosen
the same way modulo D_X, i.e. each is a lowest-weight representative.  For larger groups a vector is replaced by its
sum with another while that lowers its weight (low weight, not necessarily minimum).  This changes the basis, never
the group.  The host checks of a host-check detector are a fewest-checks
solution (exact when H has at most 2^12 dependent combinations of rows, otherwise one solution).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

from . import gf2

__all__ = ["Detector", "detectors"]


@dataclass(frozen=True)
class Detector:
    """One detector (a basis element of the detector group).

    Attributes
    ----------
    label : str
        "D1", "D2", … for products of host checks; "S1", … for spectator logicals; "R1", … for readouts.
    side : str
        "X" (an X-type operator; it catches Z errors) or "Z" (catches X errors).
    kind : str
        "checks", "spectator" or "readout" (see the module docstring).
    qubits : tuple of int
        Host qubits it acts on.
    checks : tuple of int
        For kind "checks": the rows of H_X (side "X") or H_Z whose product it is; empty otherwise.
    check_names : tuple of str
        ``host.check_name`` of those rows.
    """
    label: str
    side: str
    kind: str
    qubits: Tuple[int, ...]
    checks: Tuple[int, ...] = ()
    check_names: Tuple[str, ...] = ()

    @property
    def weight(self) -> int:
        """number of host qubits it acts on"""
        return len(self.qubits)

    def describe(self, host) -> str:
        """one line, e.g. 'D1 (weight 8) = X03·X12, on L01 L02 …'"""
        on = " ".join(host.qubit_name(q) for q in self.qubits)
        if self.kind == "checks":
            return "%s (weight %d) = %s; on %s" % (self.label, self.weight, "·".join(self.check_names), on)
        what = "fixed spectator logical" if self.kind == "spectator" else "readout"
        return "%s (weight %d), %s; on %s" % (self.label, self.weight, what, on)


def _reduce(vecs: List[np.ndarray], helpers: List[np.ndarray]) -> List[np.ndarray]:
    """lower the weights of vecs by adding other vecs or helpers while that helps (span(vecs + helpers) unchanged,
    and span(vecs) unchanged modulo span(helpers))"""
    vecs = [v.copy() for v in vecs]
    changed = True
    while changed:
        changed = False
        for i in range(len(vecs)):
            for j, w in enumerate(vecs + helpers):
                if j == i:
                    continue
                s = vecs[i] ^ w
                if s.sum() < vecs[i].sum():
                    vecs[i] = s
                    changed = True
    return sorted(vecs, key=lambda v: (int(v.sum()), tuple(np.flatnonzero(v))))


def _min_basis(vecs: List[np.ndarray], below: List[np.ndarray], n: int, limit: int = 16) -> List[np.ndarray]:
    """a basis of span(vecs + below) modulo span(below) with minimum total weight (greedy over all elements of the
    span, optimal for bases of a vector space); falls back to ``_reduce`` when the span is larger than 2^limit"""
    allv = below + vecs
    if not vecs:
        return []
    if len(allv) > limit:
        return _reduce(vecs, below)
    els = sorted((int(v.sum()), tuple(np.flatnonzero(v)), v) for v in gf2.span_elements(np.array(allv, np.uint8))
                 if v.any())
    basis = gf2.IntBasis()
    for v in below:
        basis.add(gf2.toint(v))
    out = []
    for _, _, v in els:
        if basis.add(gf2.toint(v)):
            out.append(v)
            if len(out) == len(vecs):
                break
    return out


def _fewest_checks(H: np.ndarray, v: np.ndarray, left_kernel: np.ndarray) -> np.ndarray:
    """coefficients c with c H = v and the fewest nonzero entries (enumerating c + span(left kernel) when small)"""
    c = gf2.solve_affine(H.T, v)
    if c is None:
        raise AssertionError("detector is not a product of host checks")
    if 0 < len(left_kernel) <= 12:
        best = c
        for e in gf2.span_elements(left_kernel):
            cand = c ^ e
            if cand.sum() < best.sum():
                best = cand
        c = best
    return c


def detectors(emb, side: str = "X", model: Optional[str] = None) -> List[Detector]:
    """A low-weight basis of the detector group of an embedding.

    Parameters
    ----------
    emb : Embedding
    side : {"X", "Z"}, default "X"
        "X": X-type detectors (they catch Z errors); "Z": Z-type detectors (they catch X errors).
    model : {"checks+spectators", "checks", "checks+readouts"}, optional
        The detector model (default: the embedding's own, else "checks+spectators"). "checks": only products of host
        checks; "checks+spectators": plus the fixed spectator logicals; "checks+readouts": plus the given readouts.

    Returns
    -------
    list of Detector
        Host-check detectors first (labels D1, D2, …, by weight), then spectators (S1, …) or readouts (R1, …).
        The number of host-check detectors is ``verify(emb).dims["dim_D" + side]``; with the spectators it is
        ``dims["dim_F" + side]``.

    Examples
    --------
    >>> for d in detectors(emb, "Z")[:2]:          # doctest: +SKIP
    ...     print(d.describe(emb.host))
    D1 (weight 12) = Z03·Z14; on L01 ...
    """
    from .verify import Analysis
    if side not in ("X", "Z"):
        raise ValueError("side must be 'X' or 'Z'")
    model = model or getattr(emb, "detectors", None) or "checks+spectators"
    if model not in ("checks", "checks+spectators", "checks+readouts"):
        raise ValueError("unknown detector model %r" % model)
    A = Analysis(emb)
    host = emb.host
    H = host.HX if side == "X" else host.HZ
    D = [np.asarray(r, np.uint8) for r in A.D(side)]
    D = _min_basis(D, [], emb.n)
    lk = gf2.nullspace(H.T)                           # dependent combinations of host checks
    out: List[Detector] = []
    for i, v in enumerate(D):
        c = _fewest_checks(H, v, lk)
        rows = tuple(int(r) for r in np.flatnonzero(c))
        out.append(Detector("D%d" % (i + 1), side, "checks", tuple(int(q) for q in np.flatnonzero(v)), rows,
                            tuple(host.check_name(side, r) for r in rows)))
    if model == "checks+spectators":
        F = A.F(side)
        extra = [np.asarray(r, np.uint8) for r in gf2.complement_basis(A.D(side), F, emb.n)]
        kind, pre = "spectator", "S"
    elif model == "checks+readouts":
        extra = [np.asarray(r, np.uint8) for r in emb.readout_matrix(side)]
        kind, pre = "readout", "R"
    else:
        extra, kind, pre = [], "", ""
    if extra and model == "checks+spectators":
        extra = _min_basis(extra, D, emb.n)
    for i, v in enumerate(extra):
        out.append(Detector("%s%d" % (pre, i + 1), side, kind, tuple(int(q) for q in np.flatnonzero(v))))
    return out
