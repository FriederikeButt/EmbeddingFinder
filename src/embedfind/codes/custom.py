"""Custom inner codes: ``InnerCode.from_matrices`` / ``from_supports`` / ``load`` / ``save``.

``from_matrices(QX, QZ, LX=None, LZ=None, *, d=None, name=None, labels=None, coords=None, check="auto", fold=None,
pattern=None, automorphisms="auto", diagram=None, match_catalog=True)``

Validation (§4.2; ValueError with the computed numbers): binary entries; equal column counts; Q_X Q_Zᵀ = 0;
k = n - rk Q_X - rk Q_Z = 1; L_X ⟂ Q_Z, L_Z ⟂ Q_X; L_X·L_Z = 1; L_X ∉ rs Q_X, L_Z ∉ rs Q_Z; labels unique, length n;
coords length n; a given ``d`` equals the computed distance.  Zero rows are dropped; dependent rows are kept (noted).

Derived (§4.3), each step recorded in ``InnerCode.notes``:
  * logicals: a minimum-weight X̄ (and Z̄); a self-dual code (rs Q_X = rs Q_Z) gets Z̄ = X̄; if one logical is given,
    the other is derived (minimum weight, or equal to it for a self-dual code).  For k = 1 every nontrivial Z-type
    logical has L_X·L_Z = 1, so the minimum-weight Z̄ pairs correctly (checked anyway);
  * distances (d_X, d_Z) = minimum weights of an X-type / Z-type logical: brute force over supports for n <= 20, else
    SAT (``codes.base.min_weight_logical``, descending bound until UNSAT); d = min;
  * name: given, else the matched catalog name, else ``custom[[n,1,d]]-<first 8 hex of sha256>`` of n and the RREF
    matrices of Q_X and Q_Z;
  * check spec (``check="auto"``), each candidate verified exactly by ``verify.check_inner_action``:
      1. self-dual: transversal H_XY with a pattern a (a_p = 1: H_XY then Z on p).  With p_i = 1 + 2a_i an X stabilizer
         g keeps sign + iff Σ_{i∈g} a_i ≡ |g|/2 (mod 2) (Y^⊗g = i^|g| X_g Z_g); solved on the generators; a = 0 if
         allowed, else the minimum-weight solution (smallest integer among ties) if the solution space has <= 2^16
         elements, else the particular solution of the elimination;
      2. fold-transversal H_XY for the involutive X<->Z automorphisms (exact finder if 2^rk Q_X + 2^rk Q_Z <= 2^17,
         else the nauty Tanner-graph group if pynauty is installed), tried in sorted order;
      3. transversal T (triorthogonal) if 2^rk Q_X <= 2^16;
      4. else CheckSpec("none", False).
    ``check`` may also be a kind ("transversal_HXY", "fold_HXY", "transversal_T", "none") or a CheckSpec; ``fold=`` /
    ``pattern=`` imply their kind.  A requested check that fails verification raises ValueError;
  * automorphisms (``"auto"``): exact finder if 2^rk Q_X + 2^rk Q_Z <= 2^17 (complete); else the nauty Tanner-graph
    group of the given generators (``automorphisms_complete=False``); cap 50 000 elements (above: none kept, flagged
    incomplete).  ``None`` / ``False``: not computed (trivial group, incomplete).  A sequence of permutations: taken as
    generators, each verified exactly, closed (incomplete unless ``automorphisms_complete=True`` is passed);
  * full_lift = (False, False) (conservative: only disables the C3 pre-filter);
  * match_catalog: if ``inner_isomorphism`` maps the code onto a catalog code (``inner.CATALOG_MATCH``), its name (unless
    one is given), its check (transported, re-verified; unless a check is requested) and its automorphism group
    (transported by conjugation; unless automorphisms are given) are reused.  Positions, labels and logicals stay as given.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import os
from dataclasses import replace
from typing import List, Optional, Sequence

import numpy as np

from .. import gf2
from .inner import (CATALOG_MATCH, CheckSpec, InnerCode, _closure, _exact_ok, _span_ints, by_name, inner_automorphisms,
                    inner_isomorphism)

__all__ = ["from_matrices", "from_supports", "load", "save", "from_spec", "MAX_AUT", "BRUTE_FORCE_N"]

MAX_AUT = 50000          # automorphism group cap (elements)
BRUTE_FORCE_N = 20       # distances by brute force up to this n, SAT above
PATTERN_ENUM = 2 ** 16   # minimum-weight pattern search only if the solution space is at most this large
MAX_FOLD_TRIES = 5000    # fold candidates verified at most (noted if reached)

CHECK_KINDS = ("transversal_HXY", "fold_HXY", "transversal_T", "none")


# ================================================================================================== validation helpers
def _binary(M, what: str, vector: bool = False) -> np.ndarray:
    A = np.asarray(M)
    if A.dtype == bool:
        A = A.astype(np.uint8)
    if vector:
        A = A.reshape(-1)
    elif A.ndim == 1 and A.size == 0:
        A = A.reshape(0, 0)
    elif A.ndim != 2:
        raise ValueError("%s must be a 2-D 0/1 matrix, got %d dimensions" % (what, A.ndim))
    if A.size:
        if not np.issubdtype(A.dtype, np.number):
            raise ValueError("%s must contain numbers 0/1, got dtype %s" % (what, A.dtype))
        bad = sorted(set(np.unique(A).tolist()) - {0, 1})
        if bad:
            raise ValueError("%s has entries other than 0/1: %s" % (what, bad[:5]))
    return A.astype(np.uint8)


def _mul(A, B) -> np.ndarray:
    return (A.astype(np.int64) @ B.T.astype(np.int64)) % 2


def _in_rs(v, Q) -> bool:
    return bool(gf2.in_span(v, Q)) if len(Q) and Q.any() else not np.asarray(v).any()


def _min_weight(Hdet: np.ndarray, anti: np.ndarray, n: int):
    """minimum-weight e with Hdet e = 0 and anti·e = 1: (weight, e, method).  Brute force for n <= BRUTE_FORCE_N
    (supports in lexicographic order, so the first minimum-weight one is returned), else SAT."""
    if n <= BRUTE_FORCE_N:
        cols = [gf2.toint(Hdet[:, q]) if len(Hdet) else 0 for q in range(n)]
        a = gf2.toint(anti)
        for w in range(1, n + 1):
            for supp in itertools.combinations(range(n), w):
                s, par = 0, 0
                for q in supp:
                    s ^= cols[q]
                    par ^= (a >> q) & 1
                if s == 0 and par:
                    e = np.zeros(n, np.uint8)
                    e[list(supp)] = 1
                    return w, e, "brute force"
        raise ValueError("no logical operator found (cannot happen for k = 1)")
    from .base import min_weight_logical
    w, e = min_weight_logical(Hdet if len(Hdet) else np.zeros((0, n), np.uint8), anti.reshape(1, -1), n)
    if w is None:
        raise ValueError("no logical operator found (cannot happen for k = 1)")
    return w, e.astype(np.uint8), "SAT"


def _logical_rep(Hdet: np.ndarray, stab: np.ndarray, n: int) -> np.ndarray:
    """a vector in ker Hdet outside rs stab (k = 1: one nontrivial class)"""
    K = gf2.nullspace(Hdet, n) if len(Hdet) else np.eye(n, dtype=np.uint8)
    C = gf2.complement_basis(stab, K, n) if len(stab) else K
    if len(C) != 1:
        raise ValueError("expected one logical class, found %d" % len(C))
    return C[0]


def _canon_hash(n, QX, QZ) -> str:
    h = hashlib.sha256()
    h.update(("n=%d;" % n).encode())
    for Q in (QX, QZ):
        R = gf2.span_basis(Q, n) if len(Q) else np.zeros((0, n), np.uint8)
        h.update(("%dx%d;" % R.shape).encode())
        h.update(np.ascontiguousarray(R, dtype=np.uint8).tobytes())
    return h.hexdigest()[:8]


# ================================================================================================== check derivation
def _verify_check(base: InnerCode, spec: CheckSpec):
    from ..verify import check_inner_action
    rep = check_inner_action(replace(base, check=spec))
    return bool(rep.get("ok")), rep


def _pattern_candidates(QX: np.ndarray, n: int):
    """the pattern a for transversal H_XY (module docstring, step 1), or None if the linear system has no solution"""
    rows = [r for r in QX if r.any()]
    if any(int(r.sum()) % 2 for r in rows):
        return None, "an X stabilizer generator has odd weight"
    if not rows:
        return (0,) * n, "a = 0 (no X stabilizers)"
    M = np.array(rows, np.uint8)
    rhs = np.array([(int(r.sum()) // 2) % 2 for r in rows], np.uint8)
    if not rhs.any():
        return (0,) * n, "a = 0 (no conjugate positions)"
    a0 = gf2.solve_affine(M, rhs)
    if a0 is None:
        return None, "the sign conditions have no solution"
    K = gf2.nullspace(M, n)
    if 2 ** len(K) <= PATTERN_ENUM:
        best = None
        x0 = gf2.toint(a0)
        kint = [gf2.toint(v) for v in K]
        for coef in range(2 ** len(kint)):
            x = x0
            for j, kv in enumerate(kint):
                if coef >> j & 1:
                    x ^= kv
            key = (gf2.popcount(x), x)
            if best is None or key < best:
                best = key
        a = gf2.fromint(best[1], n)
        how = "minimum-weight solution (weight %d of %d positions; %d solutions)" % (best[0], n, 2 ** len(kint))
    else:
        a = a0
        how = "particular solution (weight %d; solution space 2^%d)" % (int(a.sum()), len(K))
    return tuple(int(x) for x in a), how


def _dual_involutions(QX, QZ, n, notes):
    """sorted involutive X<->Z automorphisms (exact or nauty), or [] with a note"""
    if gf2.rank(QX) != gf2.rank(QZ):
        return []
    if _exact_ok(QX, QZ):
        duals = inner_automorphisms(QX, QZ, dual=True)
        src = "exact finder"
    else:
        from ..symmetry import nauty_generators
        res = nauty_generators(QX, QZ, dual=True)
        if res is None:
            notes.append("fold search skipped: code above the exact-span limit and pynauty not installed")
            return []
        gens, _ = res
        if not gens:
            return []
        # closure with the dual flag: a dual element maps rs Q_X -> rs Q_Z; track (perm, dual)
        els = {(tuple(range(n)), False)}
        frontier = list(els)
        while frontier and len(els) <= MAX_AUT:
            nxt = []
            for p, dp in frontier:
                for g, dg in gens:
                    q = (tuple(g[p[i]] for i in range(n)), dp != dg)
                    if q not in els:
                        els.add(q)
                        nxt.append(q)
            frontier = nxt
        if len(els) > MAX_AUT:
            notes.append("nauty dual group above %d elements: fold candidates truncated" % MAX_AUT)
        duals = sorted(p for p, dp in els if dp)
        src = "nauty Tanner-graph group (subgroup)"
    inv = [p for p in duals if all(p[p[i]] == i for i in range(n))]
    notes.append("fold candidates: %d involutive X<->Z automorphisms of %d (%s)" % (len(inv), len(duals), src))
    return inv


def _derive_check(base: InnerCode, check, fold, pattern, selfdual: bool, notes: List[str]) -> CheckSpec:
    n, QX, QZ = base.n, base.QX, base.QZ
    requested = None
    if isinstance(check, CheckSpec):
        requested = check.kind
        fold = check.fold if fold is None else fold
        pattern = check.pattern if pattern is None else pattern
    elif check != "auto":
        if check not in CHECK_KINDS:
            raise ValueError("check must be 'auto', a CheckSpec or one of %s, got %r" % (CHECK_KINDS, check))
        requested = check
    if fold is not None:
        if requested not in (None, "fold_HXY"):
            raise ValueError("fold= given with check kind %r" % requested)
        requested = "fold_HXY"
    if pattern is not None:
        if requested not in (None, "transversal_HXY"):
            raise ValueError("pattern= given with check kind %r" % requested)
        requested = "transversal_HXY"
    if requested == "none":
        notes.append("check: none (requested)")
        return CheckSpec("none", False)
    kinds = [requested] if requested else ["transversal_HXY", "fold_HXY", "transversal_T"]
    failures = []
    for kind in kinds:
        if kind == "transversal_HXY":
            if pattern is not None:
                pat = tuple(int(x) for x in pattern)
                if len(pat) != n or set(pat) - {0, 1}:
                    raise ValueError("pattern must be %d entries 0/1, got %d entries" % (n, len(pat)))
                how = "given"
            elif not selfdual:
                failures.append("transversal_HXY: not self-dual (rs Q_X != rs Q_Z)")
                continue
            else:
                pat, how = _pattern_candidates(QX, n)
                if pat is None:
                    failures.append("transversal_HXY: " + how)
                    continue
            spec = CheckSpec("transversal_HXY", True, pattern=(pat if any(pat) else None))
            ok, rep = _verify_check(base, spec)
            if ok:
                notes.append("check: transversal_HXY, pattern %s, verified by stim tableau" % how)
                return spec
            failures.append("transversal_HXY (pattern %s) failed: %s" % (how, {k: rep.get(k) for k in (
                "stabilizers_preserved", "stabilizer_signs", "X_to_Y_class", "Z_to_Z_class")}))
        elif kind == "fold_HXY":
            if fold is not None:
                cands = [tuple(int(x) for x in fold)]
                if len(cands[0]) != n:
                    raise ValueError("fold must have %d entries, got %d" % (n, len(cands[0])))
            else:
                cands = _dual_involutions(QX, QZ, n, notes)
            found = None
            for i, f in enumerate(cands):
                if i >= MAX_FOLD_TRIES:
                    notes.append("fold search stopped after %d candidates" % MAX_FOLD_TRIES)
                    break
                spec = CheckSpec("fold_HXY", True, fold=f)
                ok, rep = _verify_check(base, spec)
                if ok:
                    found = (i, spec)
                    break
            if found:
                notes.append("check: fold_HXY (candidate %d of %d), verified by stim tableau" % (found[0] + 1, len(cands)))
                return found[1]
            failures.append("fold_HXY: none of %d candidate folds verified" % len(cands))
        elif kind == "transversal_T":
            r = gf2.rank(QX)
            if 2 ** r > PATTERN_ENUM:
                failures.append("transversal_T: 2^rk Q_X = 2^%d above 2^16, not tested" % r)
                continue
            spec = CheckSpec("transversal_T", True)
            ok, rep = _verify_check(base, spec)
            if ok:
                notes.append("check: transversal_T (%s), verified (stabilizer weights mod 8)" % rep.get("logical_action"))
                return spec
            failures.append("transversal_T: X-stabilizer weights mod 8 %s, logical-coset weights mod 8 %s" % (
                rep.get("stabilizer_weights_mod8"), rep.get("logical_weights_mod8")))
    if requested:
        raise ValueError("requested check %r failed verification: %s" % (requested, "; ".join(failures)))
    notes.append("check: none found (%s)" % "; ".join(failures))
    return CheckSpec("none", False)


# ================================================================================================== automorphisms
def _verify_perms(perms, QX, QZ, n, what="automorphism"):
    mats = [(Q, gf2.rank(Q)) for Q in (QX, QZ) if len(Q)]
    out = []
    for g in perms:
        g = tuple(int(x) for x in g)
        if sorted(g) != list(range(n)):
            raise ValueError("%s %s is not a permutation of range(%d)" % (what, list(g)[:8], n))
        for Q, r in mats:
            img = np.zeros_like(Q)
            img[:, list(g)] = Q                      # column q moves to column g[q]
            if gf2.rank(np.vstack([Q, img])) != r:
                raise ValueError("%s %s does not preserve the row spaces of Q_X and Q_Z" % (what, list(g)[:8]))
        out.append(g)
    return out


def _derive_automorphisms(QX, QZ, n, automorphisms, notes):
    """(elements, complete, generators or None)"""
    if automorphisms is None or automorphisms is False:
        notes.append("automorphisms: not computed (trivial group kept)")
        return (tuple(range(n)),), False, ()
    if isinstance(automorphisms, str):
        if automorphisms != "auto":
            raise ValueError("automorphisms must be 'auto', None or a sequence of permutations")
        if _exact_ok(QX, QZ):
            els = inner_automorphisms(QX, QZ, limit=MAX_AUT + 1)
            if len(els) > MAX_AUT:
                notes.append("automorphisms: group above %d elements, none kept (incomplete)" % MAX_AUT)
                return (tuple(range(n)),), False, ()
            notes.append("automorphisms: exact finder, %d elements (complete)" % len(els))
            return tuple(els), True, None
        from ..symmetry import nauty_generators
        res = nauty_generators(QX, QZ, dual=False)
        if res is None:
            notes.append("automorphisms: code above the exact-span limit and pynauty not installed; trivial group")
            return (tuple(range(n)),), False, ()
        gens = [p for p, _ in res[0]]
        try:
            els = _closure(gens, n, max_elements=MAX_AUT)
        except ValueError:
            notes.append("automorphisms: nauty group above %d elements, none kept (incomplete)" % MAX_AUT)
            return (tuple(range(n)),), False, ()
        notes.append("automorphisms: nauty Tanner-graph group of the generators, %d elements (subgroup)" % len(els))
        return tuple(sorted(els)), False, tuple(gens)
    gens = _verify_perms(automorphisms, QX, QZ, n)
    try:
        els = _closure(gens, n, max_elements=MAX_AUT)
    except ValueError:
        raise ValueError("the given automorphisms generate more than %d elements" % MAX_AUT)
    notes.append("automorphisms: %d given generators verified, closure %d elements" % (len(gens), len(els)))
    return tuple(sorted(els)), False, tuple(gens)


# ================================================================================================== catalog matching
def _transport(sigma, perm):
    """σ⁻¹ ∘ g ∘ σ: a permutation of catalog positions -> the same symmetry on user positions"""
    n = len(sigma)
    inv = [0] * n
    for p, q in enumerate(sigma):
        inv[q] = p
    return tuple(inv[perm[sigma[p]]] for p in range(n))


def _match_catalog(user: InnerCode, notes):
    for nm in CATALOG_MATCH:
        try:
            cat = by_name(nm)
        except KeyError:
            continue
        if cat.n != user.n or cat.dim_QX != user.dim_QX or cat.dim_QZ != user.dim_QZ:
            continue
        sigma = inner_isomorphism(user, cat)
        if sigma is not None:
            notes.append("matched catalog code %s (position map σ[p] = catalog position of p: %s)" % (
                nm, "identity" if sigma == tuple(range(user.n)) else list(sigma)))
            return cat, sigma
    return None, None


# ================================================================================================== main entry
def from_matrices(QX, QZ, LX=None, LZ=None, *, d: Optional[int] = None, name: Optional[str] = None, labels=None,
                  coords=None, check="auto", fold=None, pattern=None, automorphisms="auto", diagram=None,
                  match_catalog: bool = True, automorphisms_complete: Optional[bool] = None) -> InnerCode:
    """custom inner code from check matrices; documented at :meth:`embedfind.InnerCode.from_matrices`"""
    notes: List[str] = []
    QX, QZ = _binary(QX, "QX"), _binary(QZ, "QZ")
    if QX.shape[1] != QZ.shape[1]:
        raise ValueError("QX has %d columns, QZ has %d" % (QX.shape[1], QZ.shape[1]))
    n = int(QX.shape[1])
    if n == 0:
        raise ValueError("no qubits (0 columns)")
    zx, zz = int((~QX.any(axis=1)).sum()), int((~QZ.any(axis=1)).sum())
    if zx or zz:
        QX, QZ = QX[QX.any(axis=1)], QZ[QZ.any(axis=1)]
        notes.append("zero rows dropped: %d of Q_X, %d of Q_Z" % (zx, zz))
    rx = gf2.rank(QX) if len(QX) else 0
    rz = gf2.rank(QZ) if len(QZ) else 0
    if len(QX) and len(QZ):
        C = _mul(QX, QZ)
        if C.any():
            i, j = map(int, np.argwhere(C)[0])
            raise ValueError("Q_X Q_Z^T != 0: %d anticommuting pairs, first X row %d with Z row %d" % (int(C.sum()), i, j))
    k = n - rx - rz
    if k != 1:
        raise ValueError("k = n - rk Q_X - rk Q_Z = %d - %d - %d = %d, need k = 1" % (n, rx, rz, k))
    if len(QX) > rx or len(QZ) > rz:
        notes.append("dependent rows kept: Q_X %d rows (rank %d), Q_Z %d rows (rank %d)" % (len(QX), rx, len(QZ), rz))
    QX = QX.reshape(-1, n)
    QZ = QZ.reshape(-1, n)
    selfdual = rx == rz and gf2.rank(np.vstack([QX, QZ])) == rx

    def check_logical(L, what, det, stab, detname, stabname):
        L = _binary(L, what, vector=True)
        if L.size != n:
            raise ValueError("%s has length %d, need n = %d" % (what, L.size, n))
        if len(det) and _mul(det, L.reshape(1, -1)).any():
            raise ValueError("%s is not orthogonal to %s (%d rows anticommute)" % (
                what, detname, int(_mul(det, L.reshape(1, -1)).sum())))
        if _in_rs(L, stab):
            raise ValueError("%s lies in the row space of %s (a stabilizer, not a logical)" % (what, stabname))
        return L

    if LX is not None:
        LX = check_logical(LX, "LX", QZ, QX, "Q_Z", "Q_X")
    if LZ is not None:
        LZ = check_logical(LZ, "LZ", QX, QZ, "Q_X", "Q_Z")
    if LX is not None and LZ is not None and int(LX.astype(np.int64) @ LZ.astype(np.int64)) % 2 != 1:
        raise ValueError("L_X . L_Z = 0, need 1")

    # distances: d_X with an anticommuting Z-logical representative, d_Z likewise
    antiZ = LZ if LZ is not None else _logical_rep(QX, QZ, n)
    antiX = LX if LX is not None else _logical_rep(QZ, QX, n)
    dX, eX, mX = _min_weight(QZ, antiZ, n)
    dZ, eZ, mZ = _min_weight(QX, antiX, n)
    notes.append("distances (d_X, d_Z) = (%d, %d) by %s" % (dX, dZ, mX if mX == mZ else mX + " / " + mZ))
    dist = min(dX, dZ)
    if d is not None and int(d) != dist:
        raise ValueError("given d = %d, computed distance %d (d_X = %d, d_Z = %d)" % (int(d), dist, dX, dZ))
    if LX is None and LZ is None:
        LX = eX
        LZ = eX.copy() if selfdual else eZ
        notes.append("logicals derived: X̄ minimum weight %d%s" % (dX, ", Z̄ = X̄ (self-dual)" if selfdual else
                                                                       ", Z̄ minimum weight %d" % dZ))
    elif LX is None:
        LX = LZ.copy() if selfdual else eX
        notes.append("X̄ derived: %s" % ("X̄ = Z̄ (self-dual)" if selfdual else "minimum weight %d" % dX))
    elif LZ is None:
        LZ = LX.copy() if selfdual else eZ
        notes.append("Z̄ derived: %s" % ("Z̄ = X̄ (self-dual)" if selfdual else "minimum weight %d" % dZ))
    if int(LX.astype(np.int64) @ LZ.astype(np.int64)) % 2 != 1:
        raise ValueError("derived logicals have L_X . L_Z = 0 (cannot happen for k = 1)")

    if labels is None:
        labels = tuple(range(1, n + 1))
    else:
        labels = tuple(labels)
        if len(labels) != n:
            raise ValueError("labels has %d entries, need n = %d" % (len(labels), n))
        if len(set(labels)) != n:
            raise ValueError("labels are not unique (%d distinct of %d)" % (len(set(labels)), n))
    if coords is not None:
        coords = tuple(tuple(float(x) for x in c) for c in coords)
        if len(coords) != n:
            raise ValueError("coords has %d entries, need n = %d" % (len(coords), n))
        if any(len(c) != 2 for c in coords):
            raise ValueError("every coordinate must be a pair (row, column)")

    base = InnerCode(name or "custom", QX, QZ, LX, LZ, dist, CheckSpec("none", False), labels,
                     automorphisms=(tuple(range(n)),), full_lift=(False, False), diagram=diagram, coords=coords,
                     automorphisms_complete=False, distances=(dX, dZ))

    cat, sigma = _match_catalog(base, notes) if match_catalog else (None, None)
    if name is None:
        name = cat.name if cat is not None else "custom[[%d,1,%d]]-%s" % (n, dist, _canon_hash(n, QX, QZ))

    # check
    if cat is not None and check == "auto" and fold is None and pattern is None:
        cs = cat.check
        spec = CheckSpec(cs.kind, cs.verifiable,
                         fold=tuple(sigma.index(cs.fold[sigma[p]]) for p in range(n)) if cs.fold else None,
                         pattern=tuple(cs.pattern[sigma[p]] for p in range(n)) if cs.pattern else None)
        if spec.verifiable:
            ok, rep = _verify_check(base, spec)
            if not ok:
                raise ValueError("transported catalog check failed verification: %s" % rep)
            notes.append("check: %s from catalog %s, transported and verified" % (spec.kind, cat.name))
        else:
            notes.append("check: %s (catalog %s)" % (spec.kind, cat.name))
    else:
        spec = _derive_check(base, check, fold, pattern, selfdual, notes)

    # automorphisms
    gens = None
    if cat is not None and isinstance(automorphisms, str) and automorphisms == "auto":
        els = tuple(sorted(_transport(sigma, g) for g in cat.automorphisms))
        complete = cat.automorphisms_complete
        if cat.aut_generators is not None:
            gens = tuple(_transport(sigma, g) for g in cat.aut_generators)
        notes.append("automorphisms: catalog %s group transported, %d elements%s" % (
            cat.name, len(els), "" if complete else " (subgroup)"))
    else:
        els, complete, gens = _derive_automorphisms(QX, QZ, n, automorphisms, notes)
    if automorphisms_complete is not None:
        complete = bool(automorphisms_complete)

    return replace(base, name=name, check=spec, automorphisms=els, automorphisms_complete=complete,
                   aut_generators=gens, notes=tuple(notes))


def from_supports(n: int, X, Z, LX=None, LZ=None, **kw) -> InnerCode:
    """``from_matrices`` with rows given as lists of positions 0..n-1 (logicals as one list each)"""
    def rows(sets, what):
        M = np.zeros((len(sets), n), np.uint8)
        for i, s in enumerate(sets):
            for q in s:
                if not (0 <= int(q) < n):
                    raise ValueError("%s row %d: position %s outside 0..%d" % (what, i, q, n - 1))
                M[i, int(q)] ^= 1
        return M
    vec = lambda s, what: None if s is None else rows([s], what)[0]
    return from_matrices(rows(X, "X"), rows(Z, "Z"), vec(LX, "LX"), vec(LZ, "LZ"), **kw)


# ================================================================================================== spec / files
def from_spec(d: dict) -> InnerCode:
    """the "inner" block of schema /1 or /2 -> InnerCode.  Catalog code if the name, matrices, logicals and labels match
    (its automorphism group kept); else built directly (no derivations), with the stored check verified exactly (if
    declared verifiable) and the stored automorphism generators verified and closed (trivial group if none stored)."""
    QX, QZ = np.array(d["QX"], np.uint8), np.array(d["QZ"], np.uint8)
    n = QX.shape[1]
    LX, LZ = np.array(d["LX"], np.uint8).reshape(1, -1), np.array(d["LZ"], np.uint8).reshape(1, -1)
    try:
        q = by_name(d["name"])
        if (np.array_equal(q.QX, QX) and np.array_equal(q.QZ, QZ) and np.array_equal(q.LX, LX)
                and np.array_equal(q.LZ, LZ) and list(q.labels) == list(d["labels"])):
            return q
    except KeyError:
        pass
    ck = d.get("check") or {"kind": "none", "verifiable": False}
    spec = CheckSpec(ck["kind"], bool(ck["verifiable"]), tuple(ck["fold"]) if ck.get("fold") else None,
                     tuple(ck["pattern"]) if ck.get("pattern") else None)
    coords = tuple(tuple(c) for c in d["coords"]) if d.get("coords") else None
    gens = d.get("automorphism_generators")
    if gens:
        gens = tuple(_verify_perms(gens, QX, QZ, n, "stored automorphism generator"))
        els = tuple(sorted(_closure(gens, n, max_elements=MAX_AUT)))
    else:
        gens, els = (), (tuple(range(n)),)
    complete = bool(d.get("automorphisms_complete", False))
    q = InnerCode(d["name"], QX, QZ, LX, LZ, int(d["d"]), spec, tuple(d["labels"]), automorphisms=els,
                  full_lift=tuple(d.get("full_lift", (False, False))), diagram=d.get("diagram"), coords=coords,
                  automorphisms_complete=complete,
                  distances=tuple(d["distances"]) if d.get("distances") else None, aut_generators=gens or None)
    if spec.verifiable:
        ok, rep = _verify_check(q, spec)
        if not ok:
            raise ValueError("stored check %s failed verification" % spec.kind)
    return q


def save(inner: InnerCode, path) -> None:
    path = os.fspath(path)
    if path.endswith(".npz"):
        kw = dict(QX=inner.QX, QZ=inner.QZ, LX=inner.LX[0], LZ=inner.LZ[0], name=np.array(inner.name))
        if all(isinstance(x, (int, np.integer)) for x in inner.labels):
            kw["labels"] = np.array(inner.labels, np.int64)
        else:
            kw["labels_str"] = np.array([str(x) for x in inner.labels])
        if inner.coords:
            kw["coords"] = np.array(inner.coords, float)
        np.savez(path, **kw)
        return
    with open(path, "w") as f:
        json.dump({"embedfind_inner": 1, "inner": inner.spec2()}, f, indent=1)


def load(path) -> InnerCode:
    path = os.fspath(path)
    if path.endswith(".npz"):
        z = np.load(path, allow_pickle=False)
        labels = z["labels"].tolist() if "labels" in z else (z["labels_str"].tolist() if "labels_str" in z else None)
        coords = z["coords"].tolist() if "coords" in z else None
        name = str(z["name"]) if "name" in z else None
        return from_matrices(z["QX"], z["QZ"], z["LX"], z["LZ"], labels=labels, coords=coords,
                             name=name if name and not name.startswith("custom[[") else None)
    with open(path) as f:
        d = json.load(f)
    if "inner" in d:
        d = d["inner"]
    return from_spec(d)
