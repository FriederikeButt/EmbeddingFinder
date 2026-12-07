"""Host and inner-code automorphisms.

The ``Automorphism`` type, exact automorphism tests, cycle helpers, host groups (BB affine family, tricycle groups,
nauty), symmetric-ansatz instances and their pre-filters.

Convention: ``perm[i]`` is the image of qubit i.  ``dual=True`` means the permutation maps X checks to Z checks and
Z checks to X checks (an X<->Z exchanging automorphism).
"""
from __future__ import annotations

from collections import Counter
from math import gcd
from typing import Dict, List, Optional, Sequence, Union  # noqa: F401

import numpy as np

from . import gf2

__all__ = ["Automorphism", "is_automorphism", "cycles_of", "cycle_type", "perm_order", "compose", "inverse",
           "bb_affine_family", "tricycle_group", "host_group", "logical_action", "nondual_conjugacy_classes",
           "nondual_conjugacy_classes_bruteforce", "nauty_group", "GroupResult", "close_group", "group_generators",
           "inner_class_reps", "multi_sigma_reps", "Instance", "instances", "sigma_fits"]


def cycles_of(perm: Sequence[int]) -> List[List[int]]:
    n = len(perm)
    seen = np.zeros(n, bool)
    cyc = []
    for i in range(n):
        if seen[i]:
            continue
        c = []
        j = i
        while not seen[j]:
            seen[j] = True
            c.append(j)
            j = int(perm[j])
        cyc.append(c)
    return cyc


def cycle_type(perm: Sequence[int]) -> Dict[int, int]:
    return dict(sorted(Counter(len(c) for c in cycles_of(perm)).items()))


def perm_order(perm: Sequence[int]) -> int:
    o = 1
    for c in cycles_of(perm):
        o = o * len(c) // gcd(o, len(c))
    return o


def compose(p: Sequence[int], q: Sequence[int]) -> np.ndarray:
    """(p ∘ q)[i] = p[q[i]] (apply q first)."""
    return np.asarray(p)[np.asarray(q)]


def inverse(p: Sequence[int]) -> np.ndarray:
    return np.argsort(np.asarray(p))


def _permute_columns(H: np.ndarray, perm: np.ndarray) -> np.ndarray:
    """Image of the rows of H under the qubit permutation: column i moves to column perm[i]."""
    Hp = np.zeros_like(H)
    Hp[:, perm] = H
    return Hp


def is_automorphism(perm, HX, HZ, dual: bool = False, kernels=None) -> bool:
    """exact test: the qubit permutation maps the row space of H_X onto that of H_X and of H_Z onto H_Z
    (``dual``: exchanged)"""
    """Exact: the permuted X checks lie in rs H_X (rs H_Z if dual) and the permuted Z checks in rs H_Z (rs H_X if dual).
    v in rs(H) iff v . u = 0 for every u in ker(H); ``kernels`` = (ker H_X, ker H_Z) may be passed to save time."""
    perm = np.asarray(perm, dtype=np.int64)
    n = len(perm)
    if sorted(perm.tolist()) != list(range(n)):
        return False
    HX, HZ = gf2.as_matrix(HX), gf2.as_matrix(HZ)
    if kernels is None:
        kernels = (gf2.nullspace(HX), gf2.nullspace(HZ))
    KX, KZ = kernels
    for H, K in ((HX, KZ if dual else KX), (HZ, KX if dual else KZ)):
        Hp = _permute_columns(H, perm)
        if len(K) and ((Hp.astype(np.int64) @ K.T.astype(np.int64)) % 2).any():
            return False
    return True


class Automorphism:
    """A qubit permutation that maps the code to itself.

    Parameters
    ----------
    perm : list of int
        ``perm[i]`` is the image of qubit i.
    dual : bool, default False
        True if it maps X checks to Z checks and Z checks to X checks.
    label : str or int, optional

    Use :func:`is_automorphism` to test a permutation and :func:`host_group` to get a host's group.
    """

    __slots__ = ("_perm", "dual", "label")

    def __init__(self, perm, dual: bool = False, label: Optional[Union[str, int]] = None):
        p = np.array(perm, dtype=np.int64)
        p.flags.writeable = False
        self._perm = p
        self.dual = bool(dual)
        self.label = label

    @property
    def perm(self) -> np.ndarray:
        """the permutation as a read-only array"""
        return self._perm

    @property
    def order(self) -> int:
        """Order as a qubit permutation (a dual element of odd permutation order has order 2x as a code map)."""
        return perm_order(self._perm)

    @property
    def fixed_points(self) -> int:
        """number of qubits mapped to themselves"""
        return int((self._perm == np.arange(len(self._perm))).sum())

    def cycles(self) -> List[List[int]]:
        """cycles of the permutation"""
        return cycles_of(self._perm)

    def is_automorphism_of(self, code) -> bool:
        """exact test against ``code``"""
        return is_automorphism(self._perm, code.HX, code.HZ, self.dual)

    def acts_trivially_on_logicals(self, code) -> bool:
        """True iff every logical operator is mapped to itself modulo stabilizers (non-dual elements only; a dual
        element exchanges X and Z logicals and is never trivial)."""
        if self.dual:
            return False
        LX, LZ = code.logical_basis()
        for L, H in ((LX, code.HX), (LZ, code.HZ)):
            for v in L:
                w = np.zeros_like(v)
                w[self._perm] = v
                if not gf2.in_span(v ^ w, H):
                    return False
        return True

    def __repr__(self) -> str:
        return "Automorphism(label=%r, dual=%s, order=%d, fixed=%d)" % (self.label, self.dual, self.order,
                                                                         self.fixed_points)


# ================================================================================================== host groups
import itertools as _it  # noqa: E402
import os as _os  # noqa: E402
from functools import lru_cache as _lru  # noqa: E402

_DATA = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "data")


@_lru(maxsize=None)
def _bb_affine_cached(l, m, A, B):
    from .codes.bb import BBCode
    code = BBCode(l, m, A, B)
    HX, HZ = code.HX, code.HZ
    KX, KZ = gf2.nullspace(HX), gf2.nullspace(HZ)
    n, lm = 2 * l * m, l * m
    lin = []
    for a, b, c, d in _it.product(range(l), range(l), range(m), range(m)):
        if (b * m) % l or (c * l) % m:
            continue
        img = {((a * u + b * v) % l, (c * u + d * v) % m) for u in range(l) for v in range(m)}
        if len(img) == lm:
            lin.append((a, b, c, d))
    # fast exact pre-test on one X row and one Z row (a true automorphism maps every row into the right row space);
    # survivors get the full test
    x0, z0 = HX[0].astype(np.int64), HZ[0].astype(np.int64)
    KXi, KZi = KX.T.astype(np.int64), KZ.T.astype(np.int64)

    def row_ok(row, perm, K):
        img = np.zeros(n, np.int64)
        img[perm] = row
        return not ((img @ K) % 2).any()
    found, seen = [], set()
    for (a, b, c, d) in lin:
        base = np.array([((a * u + b * v) % l) * m + (c * u + d * v) % m for u in range(l) for v in range(m)])
        for swap in (0, 1):
            for t0, t1 in _it.product(range(l), range(m)):
                tr = np.array([((u + t0) % l) * m + (v + t1) % m for u in range(l) for v in range(m)])
                perm = np.zeros(n, dtype=np.int64)
                perm[:lm] = base + swap * lm
                perm[lm:] = tr[base] + (1 - swap) * lm
                for dual in (False, True):
                    if not row_ok(x0, perm, KZi if dual else KXi) or not row_ok(z0, perm, KXi if dual else KZi):
                        continue
                    if is_automorphism(perm, HX, HZ, dual, (KX, KZ)):
                        key = (perm.tobytes(), dual)
                        if key not in seen:
                            seen.add(key)
                            found.append((perm.copy(), dual))
    group, gseen = [], set()
    for perm, dual in found:
        for t0, t1 in _it.product(range(l), range(m)):
            tr = np.array([(i // lm) * lm + (((i % lm) // m + t0) % l) * m + ((i % m) + t1) % m for i in range(n)])
            p2 = tr[perm]
            key = (p2.tobytes(), dual)
            if key not in gseen:
                gseen.add(key)
                group.append((p2, dual))
    return tuple((p, d) for p, d in group), len(lin)


def bb_affine_family(code) -> List[Automorphism]:
    """All automorphisms of a BB code of the form (block map) x (affine map of Z_l x Z_m per block, linear part
    (u, v) -> (a u + b v, c u + d v) well defined and bijective) x (relative translation of the R block) x translations,
    possibly X<->Z exchanging (dual).  Exhaustive over that family, every element checked exactly; fixed element order
    (for BB72 identical to tests/data/aut_bb72.npz).
    Label = index in this list."""
    group, _ = _bb_affine_cached(code.l, code.m, tuple(code.A), tuple(code.B))
    return [Automorphism(p, d, label=i) for i, (p, d) in enumerate(group)]


def tricycle_group(code) -> List[Automorphism]:
    """Stored Tanner-graph group (package data, from tricycle/tri_aut.py) for catalog tricycle hosts, re-checked here;
    other tricycle codes: the |G| translations."""
    fn = _os.path.join(_DATA, "tricycle_aut", "aut_%s.npz" % code.name) if code.name else None
    out = []
    if fn and _os.path.exists(fn):
        P = np.load(fn)["perms"].astype(np.int64)
        K = (gf2.nullspace(code.HX), gf2.nullspace(code.HZ))
        for i, p in enumerate(P):
            if not is_automorphism(p, code.HX, code.HZ, False, K):
                raise ValueError("stored automorphism %d of %s is not an automorphism" % (i, code.name))
            out.append(Automorphism(p, False, label=i))
        return out
    from .codes.tricycle import gelems
    return [Automorphism(code.translation(t), False, label="t%s" % (t,)) for t in gelems(code.G)]


def host_group(code, source: str = "auto", max_elements: int = 20000) -> List[Automorphism]:
    """The host automorphism group used by instances, annealing phase A and the GUI.
    source "auto": ``code.automorphisms`` -> BB affine family (keeps the aut_bb72.npz
    indices) -> stored tricycle group -> nauty Tanner-graph group (``nauty_group``; networkx fallback without pynauty)
    -> [].  "nauty": the nauty group for any host.  "catalog": built-in groups only (no nauty).  A truncated nauty group
    (above ``max_elements``) is not a group: [] is returned then (no class reduction possible), see ``nauty_group``."""
    from .codes.bb import BBCode
    from .codes.tricycle import TricycleCode
    if source not in ("auto", "nauty", "catalog"):
        raise ValueError("source must be 'auto', 'nauty' or 'catalog'")
    if source != "nauty":
        if code.automorphisms is not None:
            return list(code.automorphisms)
        if isinstance(code, BBCode):
            return bb_affine_family(code)
        if isinstance(code, TricycleCode):
            return tricycle_group(code)
        if source == "catalog":
            return []
    res = nauty_group(code, dual=True, max_elements=max_elements)
    return list(res.elements) if res.complete else []


def logical_action(g: Automorphism, code) -> np.ndarray:
    """k x k matrix A over GF(2): g(LX_i) = sum_j A[i, j] LX_j mod stabilizers (non-dual), or the image of LX_i in the
    LZ basis (dual).  Exact: coefficients are overlaps with the dual basis."""
    LX, LZ = code.logical_basis()
    img = np.zeros_like(LX)
    img[:, g.perm] = LX
    other = LX if g.dual else LZ
    return ((img.astype(np.int64) @ other.T.astype(np.int64)) % 2).astype(np.uint8)


def nondual_conjugacy_classes(auts: Sequence[Automorphism]) -> List[List[int]]:
    """Classes of the elements under conjugation by the non-dual elements (lists of indices into ``auts``, each sorted;
    classes ordered by smallest index).  Computed as orbits under conjugation by a generating set of the non-dual
    subgroup (same classes as the brute force ``nondual_conjugacy_classes_bruteforce``; tests compare both on BB72)."""
    P = [tuple(int(x) for x in a.perm) for a in auts]
    D = [bool(a.dual) for a in auts]
    key = {(P[i], D[i]): i for i in range(len(auts))}
    H = sorted({P[i] for i in range(len(auts)) if not D[i]})
    if not H:
        return [[i] for i in range(len(auts))]
    gens = _generators(H) or [H[0]]
    ginv = [_inv_t(g) for g in gens]
    cls = [-1] * len(auts)
    out = []
    for i in range(len(auts)):
        if cls[i] >= 0:
            continue
        orb, frontier = {i}, [i]
        cls[i] = len(out)
        while frontier:
            nxt = []
            for j in frontier:
                for g, gi in zip(gens, ginv):
                    c = _compose_t(_compose_t(g, P[j]), gi)
                    k = key.get((c, D[j]))
                    if k is None:
                        raise ValueError("automorphism list is not closed under conjugation")
                    if cls[k] < 0:
                        cls[k] = len(out)
                        orb.add(k)
                        nxt.append(k)
            frontier = nxt
        out.append(sorted(orb))
    return out


def nondual_conjugacy_classes_bruteforce(auts: Sequence[Automorphism]) -> List[List[int]]:
    """Brute force: classes under conjugation by every non-dual element (|G| x |G_nondual| compositions), kept for tests."""
    P = np.array([a.perm for a in auts], np.int64)
    D = np.array([a.dual for a in auts], bool)
    key = {(P[i].tobytes(), bool(D[i])): i for i in range(len(auts))}
    cls = [-1] * len(auts)
    out = []
    H = [i for i in range(len(auts)) if not D[i]]
    for i in range(len(auts)):
        if cls[i] >= 0:
            continue
        members = set()
        for h in H:
            hp, hinv = P[h], np.argsort(P[h])
            c = hp[P[i][hinv]]
            j = key.get((c.tobytes(), bool(D[i])))
            if j is None:
                raise ValueError("automorphism list is not closed under conjugation")
            members.add(j)
        for j in members:
            cls[j] = len(out)
        out.append(sorted(members))
    return out


# ================================================================================================== inner classes
def _compose_t(p, q):
    """(p ∘ q)[i] = p[q[i]] for tuples"""
    return tuple(p[i] for i in q)


def _inv_t(p):
    out = [0] * len(p)
    for i, j in enumerate(p):
        out[j] = i
    return tuple(out)


def _generators(elements):
    """a small generating set (greedy, deterministic) of the group ``elements`` (tuples)"""
    elset = set(elements)
    n = len(elements[0])
    ident = tuple(range(n))
    gens, sub = [], {ident}
    for e in elements:
        if len(sub) == len(elset):
            break
        if e in sub:
            continue
        gens.append(e)
        frontier, sub = list(sub), set(sub)
        while frontier:
            new = []
            for x in frontier:
                for g in gens:
                    y = _compose_t(g, x)
                    if y not in sub:
                        sub.add(y)
                        new.append(y)
            frontier = new
    return gens


def _classes_under(group_gens, elements):
    """orbits of ``elements`` (tuples) under conjugation by the group generated by ``group_gens``; sorted classes"""
    rem = set(elements)
    out = []
    for e in sorted(elements):
        if e not in rem:
            continue
        orb, frontier = {e}, [e]
        while frontier:
            new = []
            for x in frontier:
                for g in group_gens:
                    y = _compose_t(_compose_t(g, x), _inv_t(g))
                    if y not in orb:
                        orb.add(y)
                        new.append(y)
            frontier = new
        rem -= orb
        out.append(sorted(orb))
    return out


@_lru(maxsize=None)
def _inner_class_data(inner_name, QXb, QZb, n, aut):
    from .codes.inner import inner_automorphisms
    QX = np.frombuffer(QXb, np.uint8).reshape(-1, n)
    QZ = np.frombuffer(QZb, np.uint8).reshape(-1, n)
    aut = list(aut) or [tuple(range(n))]
    gens = _generators(aut)
    tp = _classes_under(gens, aut)
    if gf2.rank(QX) == gf2.rank(QZ) == gf2.rank(np.vstack([QX, QZ])):
        duals = sorted(aut)            # self-dual (rs Q_X = rs Q_Z): the X<->Z coset is the group itself
    else:
        duals = [tuple(p) for p in inner_automorphisms(QX, QZ, dual=True)]
    du = _classes_under(gens, duals) if duals else []
    return tp, du, (duals[0] if duals else None)


def inner_class_reps(inner, dual: bool = False):
    """Conjugacy classes (under Aut(Q)) of Aut(Q) (dual=False) or of the X<->Z exchanging coset (dual=True);
    returns [(representative, class size)]."""
    tp, du, _ = _inner_class_data(inner.name, inner.QX.tobytes(), inner.QZ.tobytes(), inner.n,
                                  tuple(inner.automorphisms))
    cl = du if dual else tp
    return [(c[0], len(c)) for c in cl]


def _partitions(m, maxpart=None):
    maxpart = maxpart or m
    if m == 0:
        yield []
        return
    for k in range(min(m, maxpart), 0, -1):
        for rest in _partitions(m - k, k):
            yield [k] + rest


def multi_sigma_reps(inner, m: int, dual: bool = False):
    """Representatives of the conjugacy classes of Aut(Q^m) = Aut(Q) ≀ S_m (dual: the X<->Z exchanging coset) acting on
    positions n_Q c + a.  Class <-> multiset of (cycle length ℓ of the copy permutation, class of the cycle product).
    Returns [(sigma tuple, label)], deterministic order.  Used to reduce the σ of the symmetric ansatz (a reduction of
    an ansatz, not a proof step)."""
    nq = inner.n
    tp, du, d0 = _inner_class_data(inner.name, inner.QX.tobytes(), inner.QZ.tobytes(), nq, tuple(inner.automorphisms))
    if dual and d0 is None:
        return []
    ident = tuple(range(nq))
    out = []
    for parts in _partitions(m):
        # class choices per cycle; cycles of equal length use non-decreasing class indices (multisets)
        choices = []
        for ell in parts:
            prod_dual = dual and (ell % 2 == 1)
            choices.append(list(range(len(du if prod_dual else tp))))
        for combo in _it.product(*choices):
            ok = all(not (parts[i] == parts[i + 1] and combo[i] > combo[i + 1]) for i in range(len(parts) - 1))
            if not ok:
                continue
            sigma = [0] * (m * nq)
            c0 = 0
            label = []
            for ell, ci in zip(parts, combo):
                prod_dual = dual and (ell % 2 == 1)
                a = (du if prod_dual else tp)[ci][0]
                if dual:
                    step = d0
                    pw = ident
                    for _ in range(ell - 1):
                        pw = _compose_t(step, pw)
                    last = _compose_t(a, _inv_t(pw))
                    maps = [step] * (ell - 1) + [last]
                else:
                    maps = [ident] * (ell - 1) + [a]
                for i in range(ell):
                    src, dst = c0 + i, c0 + (i + 1) % ell
                    for p in range(nq):
                        sigma[src * nq + p] = dst * nq + maps[i][p]
                label.append("%d%s%d" % (ell, "d" if prod_dual else "c", ci))
                c0 += ell
            out.append((tuple(sigma), "+".join(label)))
    return out


# ================================================================================================== instances
class Instance:
    """One symmetric-ansatz instance: host element g (index into the host group), σ in Aut(Q^m) (dual iff g is dual);
    the placement must satisfy π(σ(v)) = g(π(v)) and roles are g-invariant.  ``S`` fixed region (optional)."""

    __slots__ = ("g", "g_index", "sigma", "sigma_label", "S", "notes")

    def __init__(self, g: Automorphism, g_index: int, sigma, sigma_label: str, S=None):
        self.g, self.g_index, self.sigma, self.sigma_label = g, g_index, tuple(sigma), sigma_label
        self.S = None if S is None else tuple(S)
        self.notes: List[str] = []

    def to_dict(self) -> dict:
        return dict(g=self.g_index, dual=self.g.dual, order=self.g.order, fixed=self.g.fixed_points,
                    sigma=list(self.sigma), sigma_label=self.sigma_label, S=None if self.S is None else list(self.S))

    def __repr__(self):
        return "Instance(g=%d%s, ord %d, fix %d, σ=%s)" % (self.g_index, "d" if self.g.dual else "", self.g.order,
                                                        self.g.fixed_points, self.sigma_label)


def _cycle_counts(perm) -> Dict[int, int]:
    return dict(Counter(len(c) for c in cycles_of(perm)))


def sigma_fits(g: Automorphism, sigma) -> bool:
    """exact necessary condition for an equivariant injective π: every σ-cycle of length c needs its own g-cycle of
    length c, and order(σ) | order(g)"""
    cg, cs = _cycle_counts(g.perm), _cycle_counts(sigma)
    return all(cg.get(c, 0) >= k for c, k in cs.items()) and g.order % perm_order(sigma) == 0


def moves_copies(sigma, nq: int) -> bool:
    m = len(sigma) // nq
    return any(sigma[c * nq] // nq != c for c in range(m))


def instances(host, inner, m: int = 1, *, group: Optional[Sequence[Automorphism]] = None, reduce: bool = True,
              include_identity: bool = False) -> List[Instance]:
    """Deterministic list of symmetric-ansatz instances, ordered: order-3 elements with fixed points
    first, then order 2, then the rest (by order, then index).  Exact pruning: σ must fit g (cycle lengths, order); the
    translation obstruction removes σ that move copies when g acts trivially on the host logicals.  ``reduce``: one g per class under non-dual conjugation (valid when the question is invariant under non-dual
    host automorphisms, e.g. Bell candidates 'any' or 'local'); σ up to conjugacy in Aut(Q^m)."""
    G = list(group) if group is not None else host_group(host)
    if not G:
        return []
    reps = [c[0] for c in nondual_conjugacy_classes(G)] if reduce else list(range(len(G)))
    nq = inner.n
    ident = np.arange(host.n)

    def prio(i):
        g = G[i]
        o = g.order
        return (0 if (o == 3 and g.fixed_points > 0) else 1 if o == 2 else 2, o, i)
    out = []
    sig_cache = {}
    for i in sorted(reps, key=prio):
        g = G[i]
        if not include_identity and not g.dual and np.array_equal(g.perm, ident):
            continue
        if g.dual not in sig_cache:
            sig_cache[g.dual] = multi_sigma_reps(inner, m, dual=g.dual)
        trivial = None
        for sigma, lab in sig_cache[g.dual]:
            if not sigma_fits(g, sigma):
                continue
            if moves_copies(sigma, nq):
                if trivial is None:
                    trivial = g.acts_trivially_on_logicals(host)
                if trivial:
                    continue
            out.append(Instance(g, int(g.label) if isinstance(g.label, (int, np.integer)) else i, sigma, lab))
    return out


# ================================================================================================== nauty (optional)
def nauty_generators(HX, HZ, dual: bool = False):
    """Generators of the automorphism group of the Tanner graph of the given check generators,
    restricted to qubits, deduplicated and each verified exactly with ``is_automorphism``.

    Graph: vertices = qubits, X checks, Z checks (+ two type vertices t_X, t_Z if ``dual``); edges qubit-check per
    nonzero entry (+ t_X - every X check, t_Z - every Z check).  Colouring: dual=False [qubits], [X checks], [Z checks];
    dual=True [qubits], [all checks], [t_X, t_Z], so an automorphism either keeps the check types or swaps all of them.
    This is the group of the given generators, a subgroup of the code automorphism group.

    Returns (generators, order) with generators = list of (perm tuple, is_dual) and order = the Tanner-graph group
    order reported by nauty (an upper bound for the qubit group if identical check rows give extra vertex symmetries);
    None if pynauty is not installed (it is an optional extra)."""
    try:
        import pynauty
    except ImportError:
        return None
    HX, HZ = gf2.as_matrix(HX), gf2.as_matrix(HZ)
    n = HX.shape[1]
    mx, mz = len(HX), len(HZ)
    nv = n + mx + mz + (2 if dual else 0)
    adj = {v: [] for v in range(nv)}
    for k, row in enumerate(HX):
        adj[n + k] = [int(q) for q in np.flatnonzero(row)]
    for k, row in enumerate(HZ):
        adj[n + mx + k] = [int(q) for q in np.flatnonzero(row)]
    if dual:
        tX, tZ = n + mx + mz, n + mx + mz + 1
        adj[tX] = list(range(n, n + mx))
        adj[tZ] = list(range(n + mx, n + mx + mz))
        colouring = [set(range(n)), set(range(n, n + mx + mz)), {tX, tZ}]
    else:
        colouring = [set(range(n)), set(range(n, n + mx)), set(range(n + mx, n + mx + mz))]
    colouring = [c for c in colouring if c]
    g = pynauty.Graph(nv, directed=False, adjacency_dict=adj, vertex_coloring=colouring)
    gens, size1, size2, _, _ = pynauty.autgrp(g)
    kern = (gf2.nullspace(HX), gf2.nullspace(HZ))
    out, seen = [], set()
    ident = tuple(range(n))
    for gv in gens:
        perm = tuple(int(x) for x in gv[:n])
        isdual = bool(dual and gv[n + mx + mz] == n + mx + mz + 1)
        if perm == ident and not isdual:
            continue
        if (perm, isdual) in seen:
            continue
        if not is_automorphism(perm, HX, HZ, isdual, kernels=kern):
            raise RuntimeError("nauty generator failed the exact automorphism test")
        seen.add((perm, isdual))
        out.append((perm, isdual))
    return out, float(size1) * 10 ** int(size2)


# ================================================================================================== groups 
from dataclasses import dataclass as _dataclass, field as _field  # noqa: E402


@_dataclass
class GroupResult:
    """``elements``: Automorphism list (identity first; the whole group if ``complete``, else a deterministic BFS
    sample of ``max_elements``); ``generators``: verified generators; ``order``: the order reported by the backend for
    the Tanner graph (nauty: grpsize1 x 10^grpsize2; an upper bound for the qubit group when identical check rows give
    extra vertex symmetries), or len(elements) when complete; ``source``: "nauty" | "networkx" | "none".  This is the
    group of the given check generators, a subgroup of the code automorphism group."""
    elements: List[Automorphism]
    generators: List[Automorphism]
    order: float
    complete: bool
    source: str
    note: str = ""
    stats: dict = _field(default_factory=dict)


def close_group(gens, n: int, max_elements: int = 20000):
    """BFS closure of (perm tuple, dual) generators; returns (sorted list of (perm, dual) with the identity first,
    complete flag).  Above ``max_elements`` the BFS stops (deterministic order) and complete = False."""
    ident = (tuple(range(n)), False)
    seen = {ident}
    order = [ident]
    frontier = [ident]
    complete = True
    gens = [(tuple(int(x) for x in g), bool(d)) for g, d in gens]
    while frontier:
        nxt = []
        for p, dp in frontier:
            for g, dg in gens:
                q = (tuple(g[p[i]] for i in range(n)), dp != dg)
                if q not in seen:
                    if len(seen) >= max_elements:
                        complete = False
                        break
                    seen.add(q)
                    order.append(q)
                    nxt.append(q)
            if not complete:
                break
        if not complete:
            break
        frontier = nxt
    if complete:
        rest = sorted(x for x in seen if x != ident)
        return [ident] + rest, True
    return order, False


def group_generators(auts: Sequence[Automorphism]) -> List[Automorphism]:
    """a small generating set (greedy, deterministic) of a group given as an Automorphism list (dual-aware)"""
    if not auts:
        return []
    n = len(auts[0].perm)
    els = sorted((tuple(int(x) for x in a.perm), bool(a.dual)) for a in auts)
    target = set(els)
    gens, sub = [], {(tuple(range(n)), False)}
    for e in els:
        if len(sub) >= len(target):
            break
        if e in sub:
            continue
        gens.append(e)
        sub = set(close_group(gens, n, max_elements=len(target) + 1)[0])
    return [Automorphism(p, d) for p, d in gens]


def _nx_generators(HX, HZ, dual: bool, max_elements: int, cpu_seconds: float):
    """networkx fallback (no pynauty): enumerate colour-preserving automorphisms of the same Tanner graph with
    GraphMatcher, at most ``max_elements`` within ``cpu_seconds``; returns (list of (perm, dual), complete)"""
    import time
    import networkx as nx
    from networkx.algorithms import isomorphism as iso
    n, mx, mz = HX.shape[1], len(HX), len(HZ)
    G = nx.Graph()
    for q in range(n):
        G.add_node(q, c=0)
    for k in range(mx):
        G.add_node(n + k, c=1 if dual else 1)
    for k in range(mz):
        G.add_node(n + mx + k, c=1 if dual else 2)
    for k, row in enumerate(HX):
        G.add_edges_from((n + k, int(q)) for q in np.flatnonzero(row))
    for k, row in enumerate(HZ):
        G.add_edges_from((n + mx + k, int(q)) for q in np.flatnonzero(row))
    if dual:
        tX, tZ = n + mx + mz, n + mx + mz + 1
        G.add_node(tX, c=3)
        G.add_node(tZ, c=3)
        G.add_edges_from((tX, n + k) for k in range(mx))
        G.add_edges_from((tZ, n + mx + k) for k in range(mz))
    gm = iso.GraphMatcher(G, G, node_match=lambda a, b: a["c"] == b["c"])
    out, seen = [], set()
    t0 = time.process_time()
    complete = True
    for mp in gm.isomorphisms_iter():
        perm = tuple(mp[q] for q in range(n))
        isd = bool(dual and mp[n + mx + mz] == n + mx + mz + 1)
        if (perm, isd) not in seen:
            seen.add((perm, isd))
            out.append((perm, isd))
        if len(out) >= max_elements or time.process_time() - t0 > cpu_seconds:
            complete = False
            break
    return out, complete


def nauty_group(code, dual: bool = True, max_elements: int = 20000, backend: str = "auto",
                nx_cpu_seconds: float = 60.0) -> GroupResult:
    """Automorphism group of the Tanner graph of the host's check generators: pynauty generators
    (``nauty_generators``, each verified with ``is_automorphism``), BFS closure up to ``max_elements``.  Without
    pynauty (or backend="networkx"): networkx GraphMatcher enumeration (at most ``max_elements`` elements within
    ``nx_cpu_seconds``), each element verified.  Nothing found / no backend: source "none", identity only."""
    HX, HZ = code.HX, code.HZ
    n = code.n
    res = None if backend == "networkx" else nauty_generators(HX, HZ, dual=dual)
    if res is not None:
        gens, order = res
        els, complete = close_group(gens, n, max_elements)
        note = "" if complete else "closure stopped at %d elements (nauty order %.6g): a BFS sample, not a group" % (
            max_elements, order)
        if complete and len(els) != round(order):
            note = "nauty Tanner-graph order %.6g, qubit group %d (identical check rows give extra vertex symmetries)" % (
                order, len(els))
        return GroupResult([Automorphism(p, d, label=i) for i, (p, d) in enumerate(els)],
                           [Automorphism(p, d) for p, d in gens], float(order) if complete is False else len(els),
                           complete, "nauty", note, dict(nauty_order=float(order)))
    try:
        found, complete = _nx_generators(HX, HZ, dual, max_elements, nx_cpu_seconds)
    except ImportError:
        return GroupResult([Automorphism(tuple(range(n)), False, label=0)], [], 1, False, "none",
                           "neither pynauty nor networkx is installed")
    K = (gf2.nullspace(HX), gf2.nullspace(HZ))
    for p, d in found:
        if not is_automorphism(p, HX, HZ, d, K):
            raise RuntimeError("networkx automorphism failed the exact test")
    found = sorted(found, key=lambda x: (x != (tuple(range(n)), False), x))
    els = [Automorphism(p, d, label=i) for i, (p, d) in enumerate(found)]
    return GroupResult(els, group_generators(els) if complete else [], len(els) if complete else float("nan"),
                       complete, "networkx",
                       "" if complete else "networkx enumeration stopped (%d elements or %.0f CPU s)" % (
                           max_elements, nx_cpu_seconds))
