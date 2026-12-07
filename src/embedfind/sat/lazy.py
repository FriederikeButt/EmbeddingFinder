"""SAT with lazy cuts for d_t >= 4.

The base model encodes C4 for weights 1 and 2 directly.  After each SAT answer the loop decodes, per side, the target
vectors x_t (z_t) and the detector slots g_k (h_k), and enumerates every support e of weight 3 … d_t − 1 on the active
qubits (some decoded bit nonzero) with  Σ_{i∈e} g_k,i = 0 for all k  and  Σ_{i∈e} x_t,i = 1 for some t  (harmful and
undetected by the slots).  For up to ``cut_batch`` of them (lowest weight first) it adds, for every target t,
    XOR_{i∈e} x_t,i  ⇒  OR_k XOR_{i∈e} g_k,i
and solves again (incremental pysat).  Soundness: with complete slots (r >= r_complete(n, d_t)) every embedding with
escape >= d_t has slot values that detect every harmful error of weight < d_t, so each cut holds for it; a model
with no harmful undetected support up to d_t − 1 has escape >= d_t in the slot span, hence in D (D contains the
slots).  The result still goes through ``verify()``.

The loop runs in one child process (``run_isolated``) under RLIMIT_CPU for the whole loop, because an in-process
timer cannot interrupt the C solver (sat/backends.py).  Outcomes: "sat" (model returned), "unsat" (the cut model is
unsatisfiable — reported as an attempt outcome only, never as a proof that no embedding exists, since restrictions
such as fixed roles, slot counts or GHZ slots may apply), "timeout".
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional, Sequence, Tuple

__all__ = ["lazy_solve", "lazy_loop", "harmful_undetected"]


def _val(lit: int, mset: set, T: int) -> int:
    if lit == T:
        return 1
    if lit == -T:
        return 0
    return int(lit in mset) if lit > 0 else int(-lit not in mset)


def harmful_undetected(L: Sequence[Sequence[int]], G: Sequence[Sequence[int]], n: int, wmin: int, wmax: int,
                       limit: int) -> List[Tuple[int, ...]]:
    """supports e (sorted tuples) of weight wmin..wmax with Σ_e g_k = 0 for all k and Σ_e x_t = 1 for some t; L, G are
    0/1 vectors (lists) per target / slot.  Weight 3: pairs + residue groups; weight 4: residue-bucketed pairs of pairs.
    At most ``limit`` supports, lowest weight first."""
    res = [0] * n
    tb = [0] * n
    for k, g in enumerate(G):
        for i in range(n):
            if g[i]:
                res[i] |= 1 << k
    for t, x in enumerate(L):
        for i in range(n):
            if x[i]:
                tb[i] |= 1 << t
    act = [i for i in range(n) if res[i] or tb[i]]
    out: List[Tuple[int, ...]] = []
    groups: Dict[int, List[int]] = {}
    for i in act:
        groups.setdefault(res[i], []).append(i)
    pos = {i: k for k, i in enumerate(act)}
    if wmin <= 3 <= wmax:
        for a in range(len(act)):
            i = act[a]
            for b in range(a + 1, len(act)):
                j = act[b]
                g = groups.get(res[i] ^ res[j])
                if not g:
                    continue
                y = tb[i] ^ tb[j]
                for k in g:
                    if pos[k] > b and y ^ tb[k]:
                        out.append((i, j, k))
                        if len(out) >= limit:
                            return out
    if wmin <= 4 <= wmax:
        bk: Dict[int, List[Tuple[int, int]]] = {}
        for a in range(len(act)):
            for b in range(a + 1, len(act)):
                bk.setdefault(res[act[a]] ^ res[act[b]], []).append((act[a], act[b]))
        seen = set()
        for lst in bk.values():
            for u in range(len(lst)):
                i, j = lst[u]
                for v in range(u + 1, len(lst)):
                    k, l = lst[v]
                    if len({i, j, k, l}) < 4 or not (tb[i] ^ tb[j] ^ tb[k] ^ tb[l]):
                        continue
                    e = tuple(sorted((i, j, k, l)))
                    if e not in seen:
                        seen.add(e)
                        out.append(e)
                        if len(out) >= limit:
                            return out
    return out


class _Tseitin:
    def __init__(self, nv: int, T: int):
        self.nv, self.T = nv, T
        self.cls: List[List[int]] = []

    def xor(self, lits: Sequence[int]) -> int:
        lits = [l for l in lits if l != -self.T]
        par = sum(1 for l in lits if l == self.T) % 2
        lits = [l for l in lits if l != self.T]
        if not lits:
            return self.T if par else -self.T
        acc = lits[0]
        for b in lits[1:]:
            self.nv += 1
            c = self.nv
            self.cls += [[-c, acc, b], [-c, -acc, -b], [c, -acc, b], [c, acc, -b]]
            acc = c
        return -acc if par else acc


def lazy_loop(clauses, nv: int, T: int, sides, n: int, d: int, solver_name: str = "cadical195",
              cut_batch: int = 2000, max_iter: int = 100000, progress=None):
    """runs in the child: returns (outcome, model or None, stats).  ``sides`` = [(L_lits, G_lits), ...] with L_lits[t][i]
    and G_lits[k][i] literals (T / -T for constants)."""
    from pysat.solvers import Solver
    t0 = time.process_time()
    ts = _Tseitin(nv, T)
    s = Solver(name=solver_name, bootstrap_with=clauses)
    stats = dict(iterations=0, cuts=0, cuts_by_weight={}, solve_cpu=0.0, enum_cpu=0.0)
    try:
        while stats["iterations"] < max_iter:
            stats["iterations"] += 1
            a = time.process_time()
            ok = s.solve()
            stats["solve_cpu"] += time.process_time() - a
            if not ok:
                return "unsat", None, stats
            mset = set(l for l in s.get_model() if l > 0)
            a = time.process_time()
            new = []
            for L_l, G_l in sides:
                L = [[_val(l, mset, T) for l in vec] for vec in L_l]
                G = [[_val(l, mset, T) for l in vec] for vec in G_l]
                for e in harmful_undetected(L, G, n, 3, d - 1, cut_batch - len(new)):
                    new.append((e, L_l, G_l))
                if len(new) >= cut_batch:
                    break
            stats["enum_cpu"] += time.process_time() - a
            if not new:
                stats["cpu"] = round(time.process_time() - t0, 3)
                return "sat", s.get_model(), stats
            for e, L_l, G_l in new:
                dets = [ts.xor([g[i] for i in e]) for g in G_l]
                dets = [x for x in dets if x != -T]
                if any(x == T for x in dets):
                    continue
                for x in L_l:
                    h = ts.xor([x[i] for i in e])
                    if h == -T:
                        continue
                    ts.cls.append(([] if h == T else [-h]) + dets)
                w = len(e)
                stats["cuts_by_weight"][w] = stats["cuts_by_weight"].get(w, 0) + 1
            stats["cuts"] += len(new)
            for c in ts.cls:
                s.add_clause(c)
            ts.cls = []
            if progress is not None:
                progress(dict(event="cuts", iteration=stats["iterations"], cuts=stats["cuts"],
                              cpu=round(time.process_time() - t0, 1)))
        return "timeout", None, stats
    finally:
        s.delete()


def lazy_solve(M, d: int, solver: str = "pysat:cadical195", cpu_limit: Optional[float] = None,
               cut_batch: int = 2000):
    """run ``lazy_loop`` for the built model ``M`` (sat/model.py) in a child process under RLIMIT_CPU = cpu_limit.
    Returns (outcome, model or None, cpu_seconds, stats).  ``solver="kissat"``: kissat is not incremental, so every
    iteration re-solves the base model plus all cuts so far (``_kissat_loop``; each call under its own RLIMIT_CPU =
    the remaining budget, the loop itself is cheap Python)."""
    from ..isolate import run_isolated
    V = M.V
    sides = [([list(x) for x in V["xs"]], [list(g) for g in V["g"]]),
             ([list(z) for z in V["zs"]], [list(h) for h in V["h"]])]
    lim = cpu_limit if cpu_limit is not None else 3600.0
    if solver == "kissat":
        return _kissat_loop(M, sides, d, lim, cut_batch)
    name = solver.split(":", 1)[1] if solver.startswith("pysat") and ":" in solver else "cadical195"
    r = run_isolated(lazy_loop, M.enc.clauses, M.enc.nv, M.enc.T, sides, M.host.n, d, name, cut_batch,
                     cpu_seconds=lim)
    if r.status == "ok":
        outcome, model, stats = r.value
        stats["solver_used"] = "pysat:" + name
        return outcome, model, r.cpu_seconds, stats
    if r.status == "error":
        raise RuntimeError("lazy SAT loop failed:\n%s" % r.error)
    return "timeout", None, r.cpu_seconds, dict(killed=r.status, solver_used="pysat:" + name)


def _kissat_loop(M, sides, d: int, lim: float, cut_batch: int):
    from .backends import solve_cnf
    T = M.enc.T
    n = M.host.n
    ts = _Tseitin(M.enc.nv, T)
    cuts: List[List[int]] = []
    stats = dict(iterations=0, cuts=0, cuts_by_weight={}, solve_cpu=0.0, enum_cpu=0.0, solver_used="kissat")
    t0 = time.process_time()
    used = 0.0
    while True:
        left = lim - used - (time.process_time() - t0)
        if left < 1:
            return "timeout", None, used + time.process_time() - t0, stats
        stats["iterations"] += 1
        outcome, model, cpu = solve_cnf(M.enc.clauses + cuts, ts.nv, solver="kissat", cpu_limit=left)
        used += cpu
        stats["solve_cpu"] += cpu
        if outcome != "sat":
            return outcome, None, used + time.process_time() - t0, stats
        mset = set(l for l in model if l > 0)
        a = time.process_time()
        new = []
        for L_l, G_l in sides:
            L = [[_val(l, mset, T) for l in vec] for vec in L_l]
            G = [[_val(l, mset, T) for l in vec] for vec in G_l]
            for e in harmful_undetected(L, G, n, 3, d - 1, cut_batch - len(new)):
                new.append((e, L_l, G_l))
            if len(new) >= cut_batch:
                break
        stats["enum_cpu"] += time.process_time() - a
        if not new:
            return "sat", model, used + time.process_time() - t0, stats
        for e, L_l, G_l in new:
            dets = [x for x in (ts.xor([g[i] for i in e]) for g in G_l) if x != -T]
            if any(x == T for x in dets):
                continue
            for x in L_l:
                h = ts.xor([x[i] for i in e])
                if h != -T:
                    ts.cls.append(([] if h == T else [-h]) + dets)
            stats["cuts_by_weight"][len(e)] = stats["cuts_by_weight"].get(len(e), 0) + 1
        stats["cuts"] += len(new)
        cuts.extend(ts.cls)
        ts.cls = []
