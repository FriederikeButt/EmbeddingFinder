"""``find_embedding``: the user-facing search.

Scope: embedfind tries to FIND an embedding within a CPU budget.  It never claims that none exists: the result is
"found" (``verify()`` passed) or "not_found_within_budget" (every attempt listed with its restrictions).

method "auto" (policy from timing measurements):
  n <= 50: the SAT model without ansatz (fast on tri27: 1-4 s) with half of the budget, then annealing;
  n >  50: annealing (BB72: found in < 10 s) with 60 % of the budget, then the symmetric SAT sweep.
method "sat": SAT model without ansatz.  "sat-sym": symmetric SAT sweep.  "anneal": annealing only.

d_t >= 4: ``distance`` = d_t in 3..min(d_Q, 5).
  n <= 50: SAT with lazy cuts (sat/lazy.py) with half of the budget, then annealing;
  n >  50: annealing in the requested model from free placement (50 %), then a second seed with
           restart_from="current", targeted=0.3 (50 %);
  ``init=`` (a near miss): annealing from it with restart settings for near misses (restart_from="current",
           targeted=0.4, pswap / place2 0.03), code qubits may move;
  ``init=`` with ``placement`` given, or ``placement`` given: labels only.
  The symmetric SAT sweep stays available as method="sat-sym"; it is not in the auto plan for d_t >= 4.
  d_t = 5 annealing runs in the W model only (recorded as "skipped" in the checks model).

Guard rail: with ``isolate=True`` (default) the WHOLE search runs in one child process
(:func:`embedfind.isolate.run_isolated`) under RLIMIT_CPU = budget + max(30 s, 10 %), with progress forwarded line by
line.  Input validation happens in the caller's process first.  If the child is killed, the result is
"not_found_within_budget" with one attempt that records the kill.
"""
from __future__ import annotations

from typing import Callable, Optional, Sequence, Union

from . import prefilters
from .options import Attempt, Budget, Resources, SearchResult, SpectatorRule

__all__ = ["find_embedding"]

METHODS = ("auto", "sat", "sat-sym", "anneal")
NEAR_MISS = dict(restart_from="current", targeted=0.4, pswap=0.03, place2=0.03, T0=2.0)


def _scope(host, inner, m, d, detectors, resources, placement, rule) -> str:
    return ("%s cop%s of %s in %s, escape >= %d (%s); %s; placement %s; |0̄⟩ spectators <= %s" % (
        m, "y" if m == 1 else "ies", inner.name, host.name or "host (n=%d)" % host.n, d, detectors, resources.describe(),
        "free" if isinstance(placement, str) else "given", rule.max_zero_fixed))


def _validate(host, inner, m, d, method):
    if method not in METHODS:
        raise ValueError("method must be one of %s" % (METHODS,))
    if d not in (3, 4, 5):
        raise ValueError("distance must be 3, 4 or 5, got %d" % d)
    for chk in (prefilters.size(host, inner, m), prefilters.distance_cap(inner, d)):
        if chk["fires"]:
            raise ValueError("no embedding can exist: %s" % chk["reason"])


def find_embedding(host, inner, copies: int = 1, distance: int = 3, *, method: str = "auto",
                   placement: Union[str, Sequence[Sequence[int]]] = "free", resources: Resources = Resources(),
                   detectors: str = "checks+spectators", readouts=None, spectators: SpectatorRule = SpectatorRule(),
                   symmetry: Union[str, Sequence] = "auto", budget: Budget = Budget(), seed: int = 0,
                   solver: Optional[str] = None, progress: Optional[Callable] = None,
                   isolate: bool = True, init=None) -> SearchResult:
    """Search for an embedding of ``copies`` copies of ``inner`` into ``host`` within a CPU budget.

    The result is either ``"found"`` (the embedding passed :func:`embedfind.verify`) or
    ``"not_found_within_budget"``. A search never proves that no embedding exists.

    Parameters
    ----------
    host : Code
        The host code, e.g. ``hosts.bb72()`` or ``Code(HX, HZ)``.
    inner : InnerCode
        The code to embed (k = 1), e.g. ``inner_codes.steane()``.
    copies : int, default 1
        Number of copies m of the inner code. Each copy gets its own target logical pair.
    distance : int, default 3
        Required escape distance d_t (3, 4 or 5; at most the inner distance).
    method : {"auto", "sat", "sat-sym", "anneal"}, default "auto"
        ``"auto"`` chooses by host size (see Notes). ``"sat"``: one exact SAT model. ``"sat-sym"``: SAT models
        restricted to embeddings symmetric under one host automorphism, one per automorphism class.
        ``"anneal"``: simulated annealing with an exact cost.
    placement : "free" or list of lists of int, default "free"
        ``"free"`` lets the search choose the code qubits. Otherwise one list per copy giving the host qubit of
        every inner-code position, in position order; then only the roles of the other qubits are searched.
    resources : Resources
        Which states the other host qubits may be prepared in, and which Bell pairs are allowed.
    detectors : {"checks+spectators", "checks", "checks+readouts"}, default "checks+spectators"
        What counts as detected when the escape distance is computed (see ``docs/CONCEPTS.md``).
        Annealing supports the first two only.
    readouts : dict, optional
        ``{"x": [support, ...], "z": [...]}``: extra measured operators for ``detectors="checks+readouts"``
        (SAT methods only).
    spectators : SpectatorRule
        Rule on the host logicals that the preparation fixes (spectators), e.g. ``max_zero_fixed=0`` for all |+̄⟩.
    symmetry : "auto", "none", "nauty" or list of Automorphism, default "auto"
        Host symmetries for the symmetric methods. ``"auto"`` uses :func:`embedfind.symmetry.host_group`.
    budget : Budget
        CPU limits. The whole search stops at ``budget.cpu_seconds``.
    seed : int, default 0
        Random seed. Different seeds can give different embeddings or a different outcome.
    solver : str, optional
        SAT solver: ``"kissat"`` (if installed) or ``"pysat:<name>"``. Default: kissat if found, else
        ``"pysat:cadical195"``.
    progress : callable, optional
        Called after every attempt with a dict ``{"attempt", "cpu_used", "cpu_budget"}``.
    isolate : bool, default True
        Run the whole search in a child process under a hard CPU limit (budget + max(30 s, 10 %)).
    init : Embedding, optional
        Start annealing from this embedding (e.g. ``SearchResult.best_state`` of an earlier run).

    Returns
    -------
    SearchResult
        ``status``, ``embedding`` and ``report`` (None if not found), ``attempts`` (every attempt with its
        restrictions), ``cpu_seconds``; ``best_state`` holds the lowest-cost annealing state when nothing was
        found (not verified).

    Raises
    ------
    ValueError
        If no embedding can exist for size reasons (too few host qubits, inner distance below ``distance``), or
        for an unknown ``method`` or a ``distance`` outside 3..5.
    RuntimeError
        If the search fails with an error in the child process.

    Notes
    -----
    ``method="auto"``: for hosts with n ≤ 50, SAT first (half of the budget), then annealing. For n > 50,
    annealing first, then the symmetric SAT sweep. With ``SpectatorRule(max_zero_fixed=0)`` at d_t = 3 on large
    hosts, symmetric annealing comes first. Steane in BB72 takes about 6–10 CPU s; several copies or all-|+̄⟩
    spectators need larger budgets.

    Examples
    --------
    >>> from embedfind import Budget, find_embedding, hosts, inner_codes
    >>> res = find_embedding(hosts.tricycle("tri27"), inner_codes.steane(), budget=Budget(cpu_seconds=60))
    >>> res.status
    'found'
    >>> res.report.escape["checks+spectators"]          # (Z errors, X errors)
    (3, 3)
    """
    m, d = int(copies), int(distance)
    _validate(host, inner, m, d, method)
    if init is not None and (init.m != m or init.inner.n != inner.n or init.host.n != host.n):
        raise ValueError("init must be an embedding of %d copies of a code with n = %d in this host" % (m, inner.n))
    kw = dict(method=method, placement=placement, resources=resources, detectors=detectors, readouts=readouts,
              spectators=spectators, symmetry=symmetry, budget=budget, seed=seed, solver=solver, init=init)
    if not isolate:
        return _find_embedding(host, inner, m, d, progress=progress, **kw)
    from .isolate import run_isolated
    lim = budget.cpu_seconds + max(30.0, 0.1 * budget.cpu_seconds)
    res = run_isolated(_find_embedding, host, inner, m, d, cpu_seconds=lim, progress=progress,
                       progress_kw="progress", **kw)
    if res.status == "ok":
        return res.value
    if res.status == "error":
        raise RuntimeError("search failed in the child process:\n%s" % res.error)
    att = Attempt(method="isolated", instance={}, outcome=res.status, complete=False,
                  restrictions=["whole search killed (%s) at %.1f CPU s (limit %.0f s)" % (res.status, res.cpu_seconds,
                                                                                       lim)],
                  cpu_seconds=res.cpu_seconds, stats=dict(log_tail=res.log[-20:]))
    return SearchResult(status="not_found_within_budget", embedding=None, report=None,
                        scope=_scope(host, inner, m, d, detectors, resources, placement, spectators), attempts=[att],
                        cpu_seconds=res.cpu_seconds)


def _find_embedding(host, inner, m: int, d: int, *, method, placement, resources, detectors, readouts, spectators,
                    symmetry, budget, seed, solver, progress=None, init=None) -> SearchResult:
    from .sat.backends import kissat_path
    from .sat.run import sat_attempt
    from .sat.sweep import sat_sweep
    solver = solver or ("kissat" if kissat_path() else "pysat:cadical195")
    scope = _scope(host, inner, m, d, detectors, resources, placement, spectators)
    attempts = []
    used = [0.0]
    best_cost = [None]
    best_state = [None]

    def left():
        return budget.cpu_seconds - used[0]

    def record(att):
        attempts.append(att)
        used[0] += att.cpu_seconds
        if progress is not None:
            progress(dict(attempt=att.to_dict(), cpu_used=used[0], cpu_budget=budget.cpu_seconds))

    def done(emb, rep):
        if emb is not None:
            emb.distance, emb.detectors = d, detectors
        return SearchResult(status="found" if emb is not None else "not_found_within_budget", embedding=emb,
                            report=rep, scope=scope, attempts=attempts, cpu_seconds=round(used[0], 3),
                            best_cost=best_cost[0], best_state=best_state[0] if emb is None else None)

    satkw = dict(d=d, detectors=detectors, readouts=readouts, resources=resources,
                 max_zero_fixed=spectators.max_zero_fixed, solver=solver, seed=seed,
                 placement=placement if not isinstance(placement, str) else
                 ([list(c) for c in init.copies] if init is not None else "free"))

    def run_sat(share):
        lim = min(share, left())
        if lim < 1:
            return None, None
        att, emb, rep = sat_attempt(host, inner, m, cpu_limit=lim, label="sat", **satkw)
        record(att)
        return emb, rep

    def run_sweep(share, r=None):
        lim = min(share, left())
        if lim < 1 or symmetry == "none":
            return None, None
        from .symmetry import host_group, instances
        if symmetry == "auto":
            grp = None
        elif symmetry == "nauty":
            grp = host_group(host, source="nauty")
        else:
            grp = list(symmetry)
        insts = instances(host, inner, m, group=grp)
        if not insts:
            record(Attempt(method="sat-sym", instance={}, outcome="skipped", complete=False,
                           restrictions=["no host symmetry: no symmetric-ansatz instance (host group empty or no "
                                         "fitting element)"], cpu_seconds=0.0))
            return None, None
        kw_ = dict(satkw, r=r) if r is not None else satkw
        emb, rep, atts = sat_sweep(host, inner, m, insts, per_instance_cpu=budget.per_instance_seconds, total_cpu=lim,
                                   max_instances=budget.max_instances, **kw_)
        for a in atts:
            record(a)
        return emb, rep

    def run_symanneal(share, k_max=3):
        """symmetric placement + phase A for the first non-dual instances (instances() order)"""
        lim = min(share, left())
        if lim < 3 or symmetry == "none" or not isinstance(placement, str) or init is not None:
            return None, None
        import time as _t
        import numpy as _np
        from .anneal.placement import PlacementScore
        from .anneal.symplace import sym_placement
        from .symmetry import host_group, instances
        grp = host_group(host, source="nauty") if symmetry == "nauty" else (
            None if symmetry == "auto" else list(symmetry))
        insts = [i for i in instances(host, inner, m, group=grp) if not i.g.dual][:k_max]
        if not insts:
            record(Attempt(method="anneal-sym", instance={}, outcome="skipped", complete=False,
                           restrictions=["no non-dual symmetric instance (no host symmetry)"], cpu_seconds=0.0))
            return None, None
        each = lim / len(insts)
        rng = _np.random.default_rng(seed)
        sc = PlacementScore(host, inner, m)
        for ins in insts:
            t0 = _t.process_time()
            pls = sym_placement(sc, ins.g.perm, ins.sigma, rng, deadline=t0 + 0.15 * each)
            tp = _t.process_time() - t0
            if not pls:
                record(Attempt(method="anneal-sym", instance=ins.to_dict(), outcome="skipped", complete=False,
                               restrictions=["σ does not fit the host cycles"], cpu_seconds=round(tp, 3)))
                continue
            score, pl = pls[0]
            copies = [[None] * inner.n for _ in range(m)]
            for qb, pos in pl.items():
                copies[pos // inner.n][pos % inner.n] = qb
            emb, rep = run_anneal(each - tp, placement_=copies, group=[ins.g.perm], label="anneal-sym",
                                  pre_cpu=tp, inst=dict(ins.to_dict(), placement_score=score, placement_full=sc.full))
            if emb is not None:
                return emb, rep
        return None, None

    def run_anneal(share, seed_=None, placement_=None, pre_cpu=0.0, inst=None, **extra):
        lim = min(share, left())
        if lim < 1:
            return None, None
        if detectors not in ("checks", "checks+spectators"):
            record(Attempt(method="anneal", instance={}, outcome="skipped", complete=False,
                           restrictions=["annealing supports the detector models 'checks' and 'checks+spectators'"],
                           cpu_seconds=0.0))
            return None, None
        if d == 5 and detectors == "checks":
            record(Attempt(method="anneal", instance={}, outcome="skipped", complete=False,
                           restrictions=["d_t = 5 annealing runs in the W model only"],
                           cpu_seconds=0.0))
            return None, None
        from .anneal import anneal
        roles = resources.roles
        pl_ = placement_ if placement_ is not None else (None if isinstance(placement, str) else placement)
        att, emb, rep = anneal(host, inner, m, placement=pl_,
                               init=init, fix_placement=init is not None and not isinstance(placement, str),
                               detectors=detectors, cpu_seconds=lim, seed=seed if seed_ is None else seed_,
                               lam_z=spectators.prefer_plus or 0.0, ghz=("ghz_x" in roles or "ghz_z" in roles),
                               bell="bell" in roles, distance=d,
                               max_zero_fixed=spectators.max_zero_fixed,
                               accept_fn=lambda e, r: _roles_ok(e, resources), **extra)
        if inst is not None:
            att.instance = dict(att.instance, **inst)
            att.cpu_seconds = round(att.cpu_seconds + pre_cpu, 3)
            att.restrictions.append("symmetric placement (instance g%s, σ %s)" % (inst.get("g"), inst.get("sigma_label")))
        record(att)
        bh = min((ph.get("best_harm", float("inf")) for ph in att.stats.get("phases", {}).values()),
                 default=None)
        if bh is not None and (best_cost[0] is None or bh < best_cost[0]):
            best_cost[0] = bh
            if att.best_state is not None:
                best_state[0] = att.best_state
        return emb, rep

    B = budget.cpu_seconds
    second = lambda share: run_anneal(share, seed_=seed + 1000, restart_from="current", targeted=0.3)
    if method == "sat":
        plan = [(run_sat, B)]
    elif method == "sat-sym":
        plan = [(run_sweep, B)]
    elif method == "anneal" and init is not None and d >= 4:
        plan = [(lambda share: run_anneal(share, **NEAR_MISS), B)]
    elif method == "anneal":
        plan = [(run_anneal, B)]
    elif host.n <= 50:
        plan = [(run_sat, 0.5 * B), (run_anneal, B)]
    elif d == 3 and spectators.max_zero_fixed == 0:
        # symmetric placement + phase A (50 %), free annealing with the spectator stage / dual map (30 %),
        # then the symmetric SAT sweep with r = 5 detector slots (restriction recorded)
        sweep5 = lambda share: run_sweep(share, r=5)
        plan = [(run_symanneal, 0.5 * B), (run_anneal, 0.3 * B), (sweep5, B)]
    elif d >= 4:
        if init is not None:          # near miss / labels only: restart settings for near misses
            plan = [(lambda share: run_anneal(share, **NEAR_MISS), B)]
        elif not isinstance(placement, str):
            plan = [(run_anneal, B)]
        else:
            plan = [(run_anneal, 0.5 * B), (second, B)]
    else:
        plan = [(run_anneal, 0.6 * B), (run_sweep, B)]
    for step, share in plan:
        emb, rep = step(share)
        if emb is not None:
            return done(emb, rep)
        if left() < 1:
            break
    return done(None, None)


def _roles_ok(emb, resources: Resources) -> bool:
    """annealing proposes all roles; reject a result that uses a role or more pairs/GHZ than allowed"""
    c = emb.counts()
    use = dict(zero=c["zero"], plus=c["plus"], bell=c["pairs"], ghz_x=c["ghzX"], ghz_z=c["ghzZ"])
    if any(v and k not in resources.roles for k, v in use.items()):
        return False
    if resources.max_bell is not None and c["pairs"] > resources.max_bell:
        return False
    if resources.max_ghz is not None and c["ghzX"] + c["ghzZ"] > resources.max_ghz:
        return False
    if resources.bell_candidates not in ("any",):
        from .sat.model import local_pairs
        allowed = set(local_pairs(emb.host)) if resources.bell_candidates == "local" else set(
            (min(a, b), max(a, b)) for a, b in resources.bell_candidates)
        if any((min(a, b), max(a, b)) not in allowed for a, b in emb.bell):
            return False
    return True
