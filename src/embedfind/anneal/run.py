"""Annealing driver (no argparse, no files).

Stages: (1) placement: given copies, an ``init`` embedding, ``grow`` (keep an (m-1)-copy embedding, place one more
copy on its |+>/|0> qubits) or free placement annealing of the lift score; (2) phase A (only with ``group``): labels
constant on G-orbits outside ``released``, for ``frac_A`` of the budget; (3) phase FA: free moves from A's best.
Each sweep: ``sweep`` steps, T geometric T0 -> T1, restart from the best state (or from the current state,
``restart_from="current"``).  A state with cost 0 in the chosen detector model goes to ``verify(distance=d_t)``; only
a passing state is returned.  A final cost > 0 proves nothing.
``distance`` = d_t sets the defaults W (3, 1) / (3, 2, 1) / (30, 10, 3, 1), T0 6 / 4 / 3 and
sweep 6000 / 15000 / 15000 (d_t = 3 / 4 / 5); d_t = 5 runs in the W model only.  ``targeted=p`` (with ``frad``) draws a focus
qubit from the harmful supports (recomputed while the cost is <= ``focus_below``); ``pswap`` / ``place2`` move
probabilities; ``fix_placement=True`` keeps the code qubits of ``init`` in place (labels only); ``prune``: the
all-ones lemma (``targeted.prune_applies``; None = automatic).
The CPU budget is checked every step (pure Python, so it is enforced in-process).
"""
from __future__ import annotations

import math
import time
from typing import Optional, Sequence

import numpy as np

from ..options import Attempt
from ..verify import verify
from .evaluator import Evaluator, cost_of, harm_cost
from .moves import Group, is_sym, propose, random_sym_state
from .targeted import place2 as _place2, prune_applies, prune_ok, pswap as _pswap, tanner_neighbours, tmove
from .placement import PlacementScore, anneal_placement
from .state import GX, GZ, B, copy_state, check_state, embedding_from_state, state_from_embedding

__all__ = ["anneal", "DEFAULTS"]

DEFAULTS = {3: dict(W=(3.0, 1.0), T0=6.0, sweep=6000),
            4: dict(W=(3.0, 2.0, 1.0), T0=4.0, sweep=15000),
            5: dict(W=(30.0, 10.0, 3.0, 1.0), T0=3.0, sweep=15000)}


def _perm(g):
    return np.asarray(getattr(g, "perm", g), int)


def anneal(host, inner, m: int = 1, *, placement: Optional[Sequence[Sequence[int]]] = None, init=None, grow=None,
           group: Optional[Sequence] = None, released: Sequence[int] = (), detectors: str = "checks+spectators",
           cpu_seconds: float = 60.0, seed: int = 0, W=None, lam_z: float = 0.0, sweep: Optional[int] = None,
           T0: Optional[float] = None, T1: float = 0.3, frac_A: float = 0.6, ghz: bool = True, bell: bool = True,
           pf_iters: int = 4000, pf_restarts: int = 6, max_zero_fixed: Optional[int] = None, accept_fn=None,
           label: str = "anneal", distance: int = 3, restart_from: str = "best", targeted: float = 0.0,
           frad: int = 1, focus_below: float = 60.0, pswap: float = 0.0, place2: float = 0.0,
           fix_placement: bool = False, prune: Optional[bool] = None, progress=None, start_labels: str = "random",
           spectator_stage: bool = True, use_dual_map: bool = True, stage_T: float = 0.5, stage_patience: int = 2):
    """Returns (Attempt, embedding or None, report or None).  ``group``: non-dual host automorphisms (perms or
    Automorphism objects) generating G for phase A; the code region must be G-invariant.  ``max_zero_fixed``: a
    verified state is accepted only if it has at most this many |0̄⟩ spectators (f_Z).  ``accept_fn(embedding, report)``: an extra
    acceptance test (find_embedding uses it for the allowed resources); rejected states count in
    ``stats["rejected_by_verify"]`` and the search continues."""
    d_t = int(distance)
    if d_t not in DEFAULTS:
        raise ValueError("annealing supports d_t = 3, 4, 5, got %d" % d_t)
    if d_t == 5 and detectors == "checks":
        raise ValueError("annealing at d_t = 5 runs in the W model only (weight-4 counts are W-only)")
    if restart_from not in ("best", "current"):
        raise ValueError("restart_from must be 'best' or 'current'")
    W = tuple(float(w) for w in (W if W is not None else DEFAULTS[d_t]["W"]))
    if len(W) != d_t - 1:
        raise ValueError("W must have d_t - 1 = %d weights, got %d" % (d_t - 1, len(W)))
    T0 = DEFAULTS[d_t]["T0"] if T0 is None else T0
    sweep = DEFAULTS[d_t]["sweep"] if sweep is None else sweep
    w4 = detectors != "checks"
    fast_w = detectors == "checks+spectators"       # fast path for the model "checks+spectators"
    clock = time.process_time
    t0 = clock()
    deadline = t0 + cpu_seconds
    rng = np.random.default_rng(seed)
    n, nq = host.n, inner.n
    stats = dict(seed=seed, detectors=detectors, distance=d_t, W=list(W), lam_z=lam_z, sweep=sweep, T0=T0, T1=T1,
                 restart_from=restart_from, targeted=targeted, frad=frad, pswap=pswap, place2=place2)
    st0 = None
    pmove = False
    if init is not None:
        st0 = state_from_embedding(init)
        place = st0["place"]
        pmove = not fix_placement
        stats["start"] = "init" + (" (labels only)" if fix_placement else "")
    elif grow is not None:
        if grow.m != m - 1:
            raise ValueError("grow needs an embedding with m - 1 copies")
        st0 = state_from_embedding(grow)
        busy = [i for i, k in enumerate(st0["kind"]) if k in ("S", B, GZ, GX)]
        sc = PlacementScore(host, inner, m)
        best = anneal_placement(sc, rng, iters=max(1, pf_iters // 4), restarts=pf_restarts, fixed=st0["place"],
                                forbidden=busy, deadline=t0 + 0.2 * cpu_seconds, clock=clock)[0]
        place = best[1]
        for q, p in place.items():
            st0["kind"][q] = "S"
        st0["place"] = dict(place)
        stats.update(start="grow", placement_score=best[0], placement_full=sc.full)
    elif placement is not None:
        place = {int(q): c * nq + a for c, cp in enumerate(placement) for a, q in enumerate(cp)}
        stats["start"] = "placement given"
    else:
        sc = PlacementScore(host, inner, m)
        best = anneal_placement(sc, rng, iters=pf_iters, restarts=pf_restarts, deadline=t0 + 0.2 * cpu_seconds,
                                clock=clock)[0]
        place = best[1]
        pmove = True
        stats.update(start="free placement", placement_score=best[0], placement_full=sc.full)
    grp = None
    if group:
        grp = Group([_perm(g) for g in group], n, released)
        Sset = set(place)
        if any(int(g[i]) not in Sset for g in grp.G for i in Sset - grp.N):
            raise ValueError("the code region is not invariant under the group")
        stats["group_order"] = len(grp.G)
    ev = Evaluator(host, inner, m, place)
    if st0 is not None:
        st = st0
    elif start_labels == "edge" and grp is None:
        from .targeted import edge_state
        st = edge_state(host, place, rng)
        stats["start_labels"] = "edge (%d Bell pairs)" % len(st["pairs"])
    else:
        for tries in range(300):
            st = random_sym_state(n, place, grp, rng)
            for _ in range(int(rng.integers(0, 40))):
                s2, _ = propose(st, rng, grp, ghz=False)
                if s2 is not None:
                    st = s2
            if ev.evaluate(st, W, w4, fast_w)[2] == 0:
                break
        stats["init_tries"] = tries + 1
    check_state(st)
    found = [None]
    rejected = [0]

    use_prune = prune_applies(host, inner) if prune is None else bool(prune)
    stats["prune"] = use_prune
    nbr = tanner_neighbours(host) if (targeted > 0 and frad >= 2) else None
    nprune = [0]

    def focus(s):
        F = set()
        for e in ev.witnesses(s, detectors, d_t - 1):
            F.update(e)
        if nbr is not None:
            F = set(j for i in F for j in nbr[i])
        return sorted(F)

    def verify_state(s):
        emb = embedding_from_state(host, inner, m, s)
        emb.distance, emb.detectors = d_t, detectors
        return emb, verify(emb, distance=d_t, detectors=detectors)

    def accept(emb, rep):
        return (rep.ok and (max_zero_fixed is None or rep.spectators["f_Z"] <= max_zero_fixed)
                and (accept_fn is None or accept_fn(emb, rep)))
    phases = {}

    # spectator stage / dual map (only with a |0̄⟩-spectator cap): a harm-0 state whose evaluator f_Z (= verify's f_Z, tested)
    # exceeds the cap is not verified; if its f_X is within the cap and dual tools exist, its X<->Z dual is verified
    # instead; otherwise the run enters the spectator stage: harm 0 becomes a hard constraint, the objective
    # is f_Z, Metropolis at stage_T, restart from the current state.
    stage = [False]
    nstage = dict(pre_rejected=0, dual_tried=0, dual_found=0, stage_entered=0, stage_left=0, stage_moves=0,
                  stage_best_fZ=None)
    stage_idle = [0, None]          # sweeps without f_Z improvement in the stage, f_Z at the sweep start
    dt_cache = []

    def dual_tools_once():
        if not dt_cache:
            from .symplace import dual_tools
            dt_cache.append(dual_tools(host, inner) if use_dual_map else None)
        return dt_cache[0]

    def try_harm0(s_, rx_, rz_, name):
        """True if accepted (found set)"""
        if max_zero_fixed is not None and rz_["f"] > max_zero_fixed:
            nstage["pre_rejected"] += 1
            tools = dual_tools_once() if rx_["f"] <= max_zero_fixed else None
            if tools is not None:
                from .symplace import dual_map as _dmap
                nstage["dual_tried"] += 1
                emb = _dmap(embedding_from_state(host, inner, m, s_), *tools)
                emb.distance, emb.detectors = d_t, detectors
                rep = verify(emb, distance=d_t, detectors=detectors)
                if accept(emb, rep):
                    nstage["dual_found"] += 1
                    emb.meta["phase_detail"] = "X<->Z dual map of a harm-0 state"
                    found[0] = (emb, rep, name)
                    return True
                rejected[0] += 1
            if spectator_stage and not stage[0]:
                stage[0] = True
                nstage["stage_entered"] += 1
            return False
        emb, rep = verify_state(s_)
        if accept(emb, rep):
            found[0] = (emb, rep, name)
            return True
        rejected[0] += 1
        return False

    def run_phase(name, st, stop, sym):
        ev.set_place(st["place"])
        rx, rz, c1 = ev.evaluate(st, W, w4, fast_w)
        c = cost_of(rx, rz, c1, detectors, W, lam_z)
        best = (c, copy_state(st), harm_cost(rx, rz, c1, detectors, W))
        nmov = nacc = cyc = 0
        if best[2] == 0:                                 # the start state may already be a solution (init)
            try_harm0(st, rx, rz, name)
        if stage[0]:
            c = float(rz["f"])
        cur = (copy_state(st), c)
        free = not sym
        allow_place = pmove and free
        while clock() < stop and found[0] is None:
            cyc += 1
            if stage[0]:
                if stage_idle[1] is not None and cur[1] >= stage_idle[1]:
                    stage_idle[0] += 1
                else:
                    stage_idle[0] = 0
                if stage_idle[0] >= stage_patience:          # stuck: leave the stage, anneal again from the best state
                    stage[0] = False
                    stage_idle[:] = [0, None]
                    nstage["stage_left"] += 1
            if stage[0]:
                st, c = cur
                stage_idle[1] = c
            elif restart_from == "best" or cyc == 1:
                st, c = copy_state(best[1]), best[0]
            else:
                st, c = cur
            ev.set_place(st["place"])
            F = focus(st) if (free and targeted > 0 and c <= focus_below) else []
            for it in range(sweep):
                Tt = T0 * (T1 / T0) ** (it / sweep)
                r = rng.random()
                if F and r < targeted:
                    s2, mv = tmove(st, rng, F, allow_place, ghz and bell), "targeted"
                elif allow_place and r < targeted + pswap:
                    s2, mv = _pswap(st, rng), "pswap"
                elif allow_place and r < targeted + pswap + place2:
                    s2, mv = _place2(st, rng), "place2"
                else:
                    s2, mv = propose(st, rng, grp if sym else None, ghz=ghz, pmove=allow_place, bell=bell)
                if s2 is None:
                    continue
                if use_prune and not prune_ok(s2, d_t):
                    nprune[0] += 1
                    continue
                pchange = s2["place"] != ev.place
                if pchange:
                    ev.set_place(s2["place"])
                rx2, rz2, c12 = ev.evaluate(s2, W, w4, fast_w)
                c2 = cost_of(rx2, rz2, c12, detectors, W, lam_z)
                h2 = harm_cost(rx2, rz2, c12, detectors, W)
                nmov += 1
                if stage[0]:                              # spectator stage: harm 0 hard, minimise f_Z
                    nstage["stage_moves"] += 1
                    fz = float(rz2["f"])
                    if h2 == 0 and (fz <= c or rng.random() < math.exp(-(fz - c) / stage_T)):
                        st, c = s2, fz
                        nacc += 1
                        if nstage["stage_best_fZ"] is None or fz < nstage["stage_best_fZ"]:
                            nstage["stage_best_fZ"] = fz
                        if fz <= max_zero_fixed and try_harm0(st, rx2, rz2, name):
                            break
                    elif pchange:
                        ev.set_place(st["place"])
                    if clock() > stop:
                        break
                    continue
                if h2 == 0 or c2 <= c or rng.random() < math.exp(-(c2 - c) / Tt):
                    st, c = s2, c2
                    nacc += 1
                    if free and targeted > 0 and c <= focus_below:
                        F = focus(st)
                    if c < best[0]:
                        best = (c, copy_state(st), h2)
                        if progress is not None:
                            progress(dict(event="best", phase=name, cost=c, harm=h2,
                                          cpu=round(clock() - t0, 1), moves=nmov))
                    if h2 == 0:
                        if try_harm0(st, rx2, rz2, name):
                            break
                        if stage[0]:
                            c = float(rz2["f"])
                elif pchange:
                    ev.set_place(st["place"])
                if clock() > stop:
                    break
            cur = (st, c)
        phases[name] = dict(moves=nmov, accept=round(nacc / max(1, nmov), 3), best_cost=best[0],
                            best_harm=best[2], restricted=sym, cycles=cyc)
        return best

    bestA = bestF = None
    if grp is not None:
        bestA = run_phase("A", st, t0 + frac_A * cpu_seconds, True)
        assert is_sym(bestA[1], grp)
    if found[0] is None:
        bestF = run_phase("FA", bestA[1] if bestA else st, deadline, False)
    cands = [b for b in (bestA, bestF) if b is not None]
    best_overall = min(cands, key=lambda b: (b[2], b[0])) if cands else None
    cpu = clock() - t0
    stats.update(phases=phases, rejected_by_verify=rejected[0], pruned=nprune[0], spectator=nstage)
    emb = rep = None
    if found[0] is not None:
        emb, rep, ph = found[0]
        emb.meta.update(method=label, seed=seed, phase=ph)
        stats["phase_found"] = ph
    restr = ["annealing (heuristic)"]
    if placement is not None:
        restr.append("placement given")
    if grp is not None:
        restr.append("phase A symmetric (|G| = %d)" % len(grp.G))
    if init is not None and fix_placement:
        restr.append("labels only (placement of init kept)")
    if targeted > 0:
        restr.append("targeted moves p = %g, frad %d" % (targeted, frad))
    att = Attempt(method=label, instance=dict(group_order=len(grp.G) if grp else 1), outcome="found" if emb else
                  "anneal_stop", complete=False, restrictions=restr, cpu_seconds=round(cpu, 3), stats=stats)
    if emb is None and best_overall is not None:
        bs = embedding_from_state(host, inner, m, best_overall[1],
                                  meta=dict(method=label, seed=seed, best_cost=best_overall[0],
                                            best_harm=best_overall[2], note="annealing best state, not verified"))
        bs.distance, bs.detectors = d_t, detectors
        att.best_state = bs
        stats["best_harm"] = best_overall[2]
    return att, emb, rep
