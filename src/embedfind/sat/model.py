"""General SAT model of the embedding question (general host, Q, m, free/fixed placement, GHZ slots, symmetric
ansatz with σ, W-mode detectors from [H_X; L_X], spectator bound).

Variables: roles s (code), p (|+⟩), o (|0⟩), b (Bell), gz (Z-GHZ), gx (X-GHZ) per qubit (exactly one); pair variables
e_ij over the candidate pairs; GHZ slots (membership y_si, used); placement y[i][v] over positions v = n_Q c + a.
Constraints (all exact; the restriction list says which choices narrow the question):
  C1      x_t ∈ ker H_Z, x_t,i = 0 on |0⟩, equal on pairs, constant on Z-GHZ, even on X-GHZ,
          x_t|S = L_{X,t} + Σ_j γ_tj Q_X,j (position bits); z_t mirror; x_t·z_u = δ_tu.
  detect  r_X slots g_k = c_k G_X with the outside constraints and g_k|S = Σ λ_kj Q_X,j, G_X = H_X ("checks"),
          [H_X; readouts_x] ("checks+readouts"), [H_X; L_X(host)] ("checks+spectators" = W: any element of ker H_Z).
          Complete when r >= min(rank G, r_complete), r_complete = ⌊log₂(n + C(n,2))⌋ + 1 (derived: r random elements of
          the detector space miss a detectable error with probability 2^-r; union bound over <= n + C(n,2) supports).
  C4      d >= 2: ∀i: OR_t x_t,i -> OR_k g_k,i;  d >= 3: ∀i<j: OR_t (x_t,i ⊕ x_t,j) -> OR_k (g_k,i ⊕ g_k,j);
          mirror for X errors.  d >= 4: weights 3 … d − 1 as lazy cuts (sat/lazy.py), r_complete(n, d).  (Weight per qubit: Bell/GHZ₃ preparation faults are weight <= 1 modulo block
          stabilizers.)
  S1      f_Z <= K via an information set: at most K excluded host X-logical classes; for every other class j a
          representative w_j = l_j + Σ_{i excluded} a_ji l_i + d_j H_X that is trivial outside with w_j|S ⟂ Q_Z
          (= ∈ Q_X + L_X).  This states dim(F_X + span x_t + rs H_X) - rk H_X >= k - K, i.e. f_X >= k - m - K, which
          is f_Z <= K by the sum rule f_X + f_Z = k - m (exact given C1).
  ansatz  (perm, dual, σ): roles invariant (dual: p<->o, gz<->gx), e_ij = e_{g(i)g(j)} (absent image => false), GHZ
          co-membership invariant, y[g(i)][σ(v)] = y[i][v].  A restriction.
"""
from __future__ import annotations

import itertools
import math
from typing import Dict, List, Optional, Sequence

import numpy as np

from .. import gf2
from ..embedding import Embedding
from ..options import Resources
from .encoder import Enc

__all__ = ["EmbeddingModel", "build_model", "r_complete", "local_pairs"]


def r_complete(n: int, d: int = 3) -> int:
    """⌊log₂ N⌋ + 1 with N = Σ_{1 <= w < d} C(n, w) (d = 3: N = n + C(n, 2)).  Derivation: for r independent uniform elements of the detector space D, a fixed error detectable by D
    is missed by all r with probability 2^-r; the expected number of missed detectable errors among the N supports of
    weight < d is <= N 2^-r < 1 when r > log₂ N, so some choice of r elements of D detects every detectable error of
    weight < d.  Hence r slots suffice for an exact C4(d) (capped by rank of the generator matrix)."""
    N = sum(math.comb(n, w) for w in range(1, d))
    return int(math.floor(math.log2(N))) + 1


def local_pairs(host) -> List[tuple]:
    """pairs of qubits that share a host check (X or Z)"""
    out = set()
    for H in (host.HX, host.HZ):
        for row in H:
            sup = [int(q) for q in np.flatnonzero(row)]
            out.update(itertools.combinations(sup, 2))
    return sorted(out)


class EmbeddingModel:
    def __init__(self, enc: Enc, V: dict, host, inner, m: int, restrictions: List[str], complete: bool, params: dict):
        self.enc, self.V, self.host, self.inner, self.m = enc, V, host, inner, m
        self.restrictions, self.complete, self.params = restrictions, complete, params

    @property
    def nvars(self) -> int:
        return self.enc.nv

    @property
    def nclauses(self) -> int:
        return len(self.enc.clauses)

    def solve(self, solver: str = "pysat:cadical195", cpu_limit: Optional[float] = None, seed: int = 0):
        from .backends import solve_cnf
        return solve_cnf(self.enc.clauses, self.enc.nv, solver=solver, cpu_limit=cpu_limit, seed=seed)

    def decode(self, model: Sequence[int], meta: Optional[dict] = None) -> Embedding:
        mset = set(l for l in model if l > 0)
        T = self.enc.T

        def isT(l):
            if l == T:
                return True
            if l == -T:
                return False
            return (l in mset) if l > 0 else (-l not in mset)
        V, n = self.V, self.host.n
        val = lambda vs: [i for i in range(n) if isT(vs[i])]
        zero, plus = val(V["o"]), val(V["p"])
        bell = [pr for pr, v in V["e"].items() if isT(v)]
        ghz_z = [tuple(i for i in range(n) if isT(sl["y"][i])) for sl in V["zsl"] if isT(sl["used"])]
        ghz_x = [tuple(i for i in range(n) if isT(sl["y"][i])) for sl in V["xsl"] if isT(sl["used"])]
        N = V["N"]
        pos = [None] * N
        for i in range(n):
            for v in range(N):
                if isT(V["y"][i][v]):
                    pos[v] = i
        nq = self.inner.n
        copies = [[pos[c * nq + a] for a in range(nq)] for c in range(self.m)]
        meta = dict(meta or {})
        meta.setdefault("method", "sat")
        meta.setdefault("model", dict(self.params, nvars=self.nvars, nclauses=self.nclauses,
                                      restrictions=list(self.restrictions), complete=self.complete))
        return Embedding(self.host, self.inner, copies, zero, plus, bell, ghz_x, ghz_z,
                         meta=meta)


def build_model(host, inner, m: int = 1, *, d: int = 3, detectors: str = "checks+spectators", readouts=None,
                r="complete", placement="free", region: Optional[Sequence[int]] = None,
                resources: Resources = Resources(), max_zero_fixed: Optional[int] = None, sym=None,
                ghz_slots: Optional[int] = None, fix_roles: Optional[Dict[int, str]] = None,
                fix_pairs: Optional[Sequence[Sequence[int]]] = None) -> EmbeddingModel:
    """Build the CNF.  ``placement``: "free" or a sequence of copies (host qubit per position: fixed π).
    ``region``: candidate code qubits.  ``sym``: list of Instance or (perm, dual, sigma).  ``ghz_slots``: slots per GHZ
    type (default: min(2, possible), recorded as a restriction when fewer than the question allows)."""
    if d not in (2, 3, 4, 5):
        raise ValueError("d must be 3, 4 or 5 (d = 2 as a pipeline control); weights >= 3 are lazy cuts (sat/lazy.py)")
    HX, HZ = host.HX, host.HZ
    n = host.n
    nq = inner.n
    N = m * nq
    QXm, QZm, LXm, LZm = inner.multi(m)
    E = Enc()
    T, F = E.T, -E.T
    restrictions: List[str] = []
    roles = resources.roles
    readouts = readouts or {}

    # ------------------------------------------------------------------ roles
    def rolevars(name):
        return [E.new() for _ in range(n)] if name in roles else [F] * n
    s = [E.new() for _ in range(n)]
    p, o = rolevars("plus"), rolevars("zero")
    b = rolevars("bell")
    max_triples = max(0, (n - N) // 3)
    K = {}
    for typ in ("ghz_z", "ghz_x"):
        if typ not in roles:
            K[typ] = 0
            continue
        want = max_triples if resources.max_ghz is None else min(resources.max_ghz, max_triples)
        k_ = want if ghz_slots is None and want <= 2 else (min(2, want) if ghz_slots is None else min(ghz_slots, want))
        if k_ < want:
            restrictions.append("at most %d %s triples (question allows %d)" % (k_, typ, want))
        K[typ] = k_
    gz = [E.new() for _ in range(n)] if K["ghz_z"] else [F] * n
    gx = [E.new() for _ in range(n)] if K["ghz_x"] else [F] * n
    for i in range(n):
        labs = [l for l in (s[i], p[i], o[i], b[i], gz[i], gx[i]) if l != F]
        E.clauses.append(labs)
        for u, v in itertools.combinations(labs, 2):
            E.clauses.append([-u, -v])
    if region is not None:
        rs = set(int(q) for q in region)
        for i in range(n):
            if i not in rs:
                E.unit(-s[i])
    # ------------------------------------------------------------------ Bell pairs
    if "bell" not in roles:
        plist = []
    elif resources.bell_candidates == "any":
        plist = list(itertools.combinations(range(n), 2))
    elif resources.bell_candidates == "local":
        plist = local_pairs(host)
    else:
        plist = sorted(set((min(i, j), max(i, j)) for i, j in resources.bell_candidates))
    e = {pr: E.new() for pr in plist}
    inc = {i: [] for i in range(n)}
    for (i, j), v in e.items():
        inc[i].append(v)
        inc[j].append(v)
    for i in range(n):
        if b[i] == F:
            continue
        E.clauses.append([-b[i]] + inc[i])
        for v in inc[i]:
            E.clauses.append([-v, b[i]])
        E.card(inc[i], 1, "atmost")
    if resources.max_bell is not None and e:
        E.card(list(e.values()), resources.max_bell, "atmost")

    # ------------------------------------------------------------------ GHZ slots
    def make_slots(Kn, lab):
        slots = []
        for sidx in range(Kn):
            yv = {i: E.new() for i in range(n)}
            used = E.new()
            for i in range(n):
                E.clauses.append([-yv[i], used])
            E.card(list(yv.values()), 3, "atmost")
            negs = []
            for _ in range(3):
                nv_ = E.new()
                E.eq(nv_, -used)
                negs.append(nv_)
            E.card(list(yv.values()) + negs, 3, "atleast")
            if sidx > 0:                          # slot order breaks symmetry
                prev = slots[-1]
                E.clauses.append([-used, prev["used"]])
                for i in range(n):
                    E.clauses.append([-yv[i]] + [prev["y"][j] for j in range(i)])
            slots.append(dict(y=yv, used=used))
        for i in range(n):
            mem = [sl["y"][i] for sl in slots]
            if mem:
                E.clauses.append([-lab[i]] + mem)
                for v in mem:
                    E.clauses.append([-v, lab[i]])
                if len(mem) > 1:
                    E.card(mem, 1, "atmost")
        return slots
    zsl = make_slots(K["ghz_z"], gz)
    xsl = make_slots(K["ghz_x"], gx)
    if resources.max_ghz is not None and (zsl or xsl):
        E.card([sl["used"] for sl in zsl + xsl], resources.max_ghz, "atmost")

    def slot_const(vec, slots):
        for sl in slots:
            c = E.new()
            for i in range(n):
                E.clauses.append([-sl["y"][i], -vec[i], c])
                E.clauses.append([-sl["y"][i], vec[i], -c])

    def slot_even(vec, slots):
        for sl in slots:
            E.unit(-E.XOR([E.AND(sl["y"][i], vec[i]) for i in range(n)]))

    def ghz_out(vec, typ):
        if typ == "X":
            slot_const(vec, zsl)
            slot_even(vec, xsl)
        else:
            slot_const(vec, xsl)
            slot_even(vec, zsl)

    def pair_equal(vec):
        for (i, j), v in e.items():
            if vec[i] != vec[j]:
                E.eq(vec[i], vec[j], cond=(v,))

    # ------------------------------------------------------------------ placement
    fixed_place = None
    if isinstance(placement, str):
        if placement != "free":
            raise ValueError("placement must be 'free' or a list of copies")
        y = [[E.new() for _ in range(N)] for _ in range(n)]
        for i in range(n):
            E.clauses.append([-s[i]] + y[i])
            for v in range(N):
                E.clauses.append([-y[i][v], s[i]])
            E.card(y[i], 1, "atmost")
        for v in range(N):
            E.card([y[i][v] for i in range(n)], 1, "equals")
    else:
        cps = [list(c) for c in placement]
        if len(cps) != m or any(len(c) != nq for c in cps):
            raise ValueError("fixed placement has the wrong shape")
        fixed_place = {int(q): c * nq + a for c in range(m) for a, q in enumerate(cps[c])}
        y = [[F] * N for _ in range(n)]
        for i in range(n):
            if i in fixed_place:
                y[i][fixed_place[i]] = T
                E.unit(s[i])
            else:
                E.unit(-s[i])

    def bits(M):
        return [[E.OR([y[i][v] for v in range(N) if M[j, v]]) for j in range(M.shape[0])] for i in range(n)]
    ax, az, lx, lz = bits(QXm), bits(QZm), bits(LXm), bits(LZm)

    # ------------------------------------------------------------------ C1
    def out_vec(Hker, triv, typ, lbit, abit, t):
        L = [E.new() for _ in range(n)]
        for row in Hker:
            sup = np.flatnonzero(row)
            if len(sup):
                E.unit(-E.XOR([L[i] for i in sup]))
        gam = [E.new() for _ in range(len(abit[0]))]
        for i in range(n):
            E.clauses.append([-L[i], -triv[i]])
            inner_val = E.XOR([E.AND(gam[j], abit[i][j]) for j in range(len(gam))] + [lbit[i][t]])
            E.eq(L[i], inner_val, cond=(s[i],))
        pair_equal(L)
        ghz_out(L, typ)
        return L
    xs = [out_vec(HZ, o, "X", lx, ax, t) for t in range(m)]
    zs = [out_vec(HX, p, "Z", lz, az, t) for t in range(m)]
    for t in range(m):
        for u in range(m):
            par = E.XOR([E.AND(xs[t][i], zs[u][i]) for i in range(n)])
            E.unit(par if t == u else -par)

    # ------------------------------------------------------------------ detectors
    LXh, LZh = host.logical_basis()

    def gen_matrix(side):
        Hs = HX if side == "X" else HZ
        if detectors == "checks":
            return Hs
        if detectors == "checks+spectators":
            return np.vstack([Hs, LXh if side == "X" else LZh])
        if detectors == "checks+readouts":
            R = readouts.get(side.lower(), ())
            if not len(R):
                return Hs
            Rm = np.zeros((len(R), n), np.uint8)
            for k_, sup in enumerate(R):
                Rm[k_, list(sup)] = 1
            return np.vstack([Hs, Rm])
        raise ValueError("unknown detector model %r" % detectors)
    rc = r_complete(n, max(d, 3))
    rs_ = {}
    for side in ("X", "Z"):
        G = gen_matrix(side)
        need = min(gf2.rank(G), rc)
        if r == "complete":
            rs_[side] = need
        else:
            rr = r[0 if side == "X" else 1] if isinstance(r, (tuple, list)) else int(r)
            rs_[side] = rr
            if rr < need:
                restrictions.append("r_%s = %d < %d (detector slots)" % (side, rr, need))

    def dets(side, triv, typ, abit, dimq):
        G = gen_matrix(side)
        out = []
        for _ in range(rs_[side]):
            c = [E.new() for _ in range(G.shape[0])]
            g = [E.XOR([c[q] for q in np.flatnonzero(G[:, i])]) for i in range(n)]
            lam = [E.new() for _ in range(dimq)]
            for i in range(n):
                E.clauses.append([-g[i], -triv[i]])
                E.eq(g[i], E.XOR([E.AND(lam[j], abit[i][j]) for j in range(dimq)]), cond=(s[i],))
            pair_equal(g)
            ghz_out(g, typ)
            out.append(g)
        return out
    gdet = dets("X", o, "X", ax, QXm.shape[0])
    hdet = dets("Z", p, "Z", az, QZm.shape[0])

    # ------------------------------------------------------------------ C4 (d <= 3)
    for Ls, D in ((xs, gdet), (zs, hdet)):
        for i in range(n):
            E.clauses.append([-E.OR([L[i] for L in Ls])] + [dd[i] for dd in D])
        if d >= 3:
            for i, j in itertools.combinations(range(n), 2):
                harm = E.OR([E.XOR2(L[i], L[j]) for L in Ls])
                if harm == F:
                    continue
                det = E.OR([E.XOR2(dd[i], dd[j]) for dd in D])
                E.clauses.append([-harm, det])

    # ------------------------------------------------------------------ S1: f_Z <= K
    k = host.k
    if max_zero_fixed is not None and max_zero_fixed < k - m:
        Kz = max_zero_fixed
        sel = [E.new() for _ in range(k)] if Kz > 0 else [F] * k
        if Kz > 0:
            E.card(sel, Kz, "atmost")
        for j in range(k):
            a = {}
            for i in range(k):
                if i != j and Kz > 0:
                    a[i] = E.new()
                    E.clauses.append([-a[i], sel[i]])
                    E.clauses.append([-sel[j], -a[i]])
            dvars = [E.new() for _ in range(HX.shape[0])]
            w = [E.XOR(([T] if LXh[j][q] else []) + [a[i] for i in a if LXh[i][q]] +
                       [dvars[rr] for rr in np.flatnonzero(HX[:, q])]) for q in range(n)]
            cond = (-sel[j],) if sel[j] != F else ()
            for q in range(n):
                E.clauses.append([-c for c in cond] + [-o[q], -w[q]] if cond else [-o[q], -w[q]])
            for (i1, i2), ev in e.items():
                E.eq(w[i1], w[i2], cond=(ev,) + cond)
            # GHZ compatibility (X side) under the condition
            for sl in zsl:
                cvar = E.new()
                for q in range(n):
                    E.clauses.append(([sel[j]] if cond else []) + [-sl["y"][q], -w[q], cvar])
                    E.clauses.append(([sel[j]] if cond else []) + [-sl["y"][q], w[q], -cvar])
            for sl in xsl:
                par = E.XOR([E.AND(sl["y"][q], w[q]) for q in range(n)])
                E.clauses.append(([sel[j]] if cond else []) + [-par])
            # w|S orthogonal to every lifted Q_Z row
            for rr in range(QZm.shape[0]):
                par = E.XOR([E.AND(w[q], az[q][rr]) for q in range(n)])
                E.clauses.append(([sel[j]] if cond else []) + [-par])
    elif max_zero_fixed is not None:
        pass                                     # K >= k - m: no constraint

    # ------------------------------------------------------------------ symmetric ansatz
    sym_list = []
    for item in sym or []:
        if hasattr(item, "g"):
            sym_list.append((np.asarray(item.g.perm), bool(item.g.dual), tuple(item.sigma)))
        else:
            sym_list.append((np.asarray(item[0]), bool(item[1]), tuple(item[2])))
    if sym_list:
        restrictions.append("symmetric ansatz (%s)" % ", ".join(
            "g%s%s" % (getattr(it, "g_index", "?"), "d" if d_ else "") for it, (_, d_, _) in
            zip(sym or [], sym_list)))
    link = None
    for perm, dual, sig in sym_list:
        for i in range(n):
            gi = int(perm[i])
            E.eq(s[i], s[gi])
            E.eq(b[i], b[gi])
            if dual:
                E.eq(p[i], o[gi]); E.eq(o[i], p[gi]); E.eq(gz[i], gx[gi]); E.eq(gx[i], gz[gi])
            else:
                E.eq(p[i], p[gi]); E.eq(o[i], o[gi]); E.eq(gz[i], gz[gi]); E.eq(gx[i], gx[gi])
            if fixed_place is None:
                for v in range(N):
                    E.eq(y[i][v], y[gi][int(sig[v])])
            elif i in fixed_place:
                # fixed placement: sigma is forced (sigma = pi^-1 g pi), so only g-invariance of S is required; the
                # given sigma (a class representative) is ignored.  Any solution is still checked by verify().
                if gi not in fixed_place:
                    E.unit(F)                    # S not g-invariant: instance infeasible
        for (i, j), v in e.items():
            key = (min(int(perm[i]), int(perm[j])), max(int(perm[i]), int(perm[j])))
            if key in e:
                E.eq(v, e[key])
            else:
                E.unit(-v)
        if zsl or xsl:
            if link is None:
                link = {}
                for i, j in itertools.combinations(range(n), 2):
                    link[(i, j)] = (E.OR([E.AND(sl["y"][i], sl["y"][j]) for sl in zsl]) if zsl else F,
                                    E.OR([E.AND(sl["y"][i], sl["y"][j]) for sl in xsl]) if xsl else F)
            for (i, j), (lzv, lxv) in link.items():
                key = (min(int(perm[i]), int(perm[j])), max(int(perm[i]), int(perm[j])))
                tz, tx = link[key]
                if dual:
                    tz, tx = tx, tz
                E.eq(lzv, tz)
                E.eq(lxv, tx)

    # ------------------------------------------------------------------ fixings
    if fix_roles:
        lab = {"code": s, "plus": p, "zero": o, "bell": b, "ghz_z": gz, "ghz_x": gx}
        for i, rname in fix_roles.items():
            E.unit(lab[rname][int(i)])
        restrictions.append("roles of %d qubits fixed" % len(fix_roles))
    if fix_pairs:
        for pr in fix_pairs:
            key = (min(pr), max(pr))
            E.unit(e[key] if key in e else F)
        restrictions.append("%d Bell pairs fixed" % len(fix_pairs))
    if fixed_place is not None:
        pass                                     # a fixed placement is part of the question (scope), not a restriction
    V = dict(s=s, p=p, o=o, b=b, gz=gz, gx=gx, zsl=zsl, xsl=xsl, e=e, y=y, xs=xs, zs=zs, g=gdet, h=hdet, N=N)
    params = dict(host=host.name, inner=inner.name, m=m, d=d, detectors=detectors, r_X=rs_["X"], r_Z=rs_["Z"],
                  r_complete=rc, placement="free" if fixed_place is None else "fixed", region=region is not None,
                  ghz_slots=dict(K), max_zero_fixed=max_zero_fixed, resources=resources.describe(),
                  sym=len(sym_list))
    return EmbeddingModel(E, V, host, inner, m, restrictions, complete=not restrictions, params=params)
