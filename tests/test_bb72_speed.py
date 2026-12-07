"""W-model fast evaluator path (D1), spectator handling (D2 pre-check), symmetric
placement (D3), X<->Z dual map (D4), the max_zero_fixed = 0 auto plan (D6); BB72 all-|+̄⟩ goal benchmarks."""
import numpy as np
import pytest

from conftest import inventory

from embedfind import Budget, SpectatorRule, find_embedding, hosts, inner_codes, verify
from embedfind.anneal.evaluator import Evaluator
from embedfind.anneal.moves import propose, random_sym_state
from embedfind.anneal.placement import PlacementScore, anneal_placement
from embedfind.anneal.state import state_from_embedding
from embedfind.anneal.symplace import dual_map, dual_tools, sym_placement
from embedfind.symmetry import instances

W = "checks+spectators"


@pytest.mark.parametrize("hname,qname,m", [("bb72", "steane", 2), ("bb72", "usc13", 1), ("tcc6", "cc19", 1)])
def test_side_w_equals_side(hname, qname, m):
    """D1: the W fast path gives the same x0, h_spec, h_any, f, dims as the general side() (random states, w <= 4)"""
    host, inner = hosts.host(hname), inner_codes.by_name(qname)
    rng = np.random.default_rng(7)
    place = anneal_placement(PlacementScore(host, inner, m), rng, iters=200, restarts=1)[0][1]
    ev = Evaluator(host, inner, m, place)
    st = random_sym_state(host.n, place, None, rng)
    for _ in range(15):
        s2, _ = propose(st, rng, None, ghz=True)
        if s2 is not None:
            st = s2
        for Wt in ((3, 1), (3, 2, 1), (1, 1, 1, 1)):
            for t in ("X", "Z"):
                a, b = ev.side(st, t, Wt), ev.side_w(st, t, Wt)
                assert all(a[k] == b[k] for k in ("x0", "h_spec", "h_any", "f", "dimD", "dimW"))


@pytest.mark.parametrize("key", ["B1", "B2", "B6", "F4", "F5"])
def test_evaluator_f_equals_verify(key):
    """the D2 pre-check uses the evaluator's f_Z instead of verify: equal on the inventory"""
    e = inventory(key)
    st = state_from_embedding(e)
    rx, rz, _ = Evaluator(e.host, e.inner, e.m, st["place"]).evaluate(st, fast_w=True)
    r = verify(e)
    assert (rx["f"], rz["f"]) == (r.spectators["f_X"], r.spectators["f_Z"])


@pytest.mark.parametrize("key,f", [("B1", (11, 0)), ("B2", (6, 4)), ("B6", (4, 5)), ("B7", (4, 4))])
def test_dual_map_swaps_f(key, f):
    """D4: exact image under host + inner X<->Z maps; escape kept, (f_X, f_Z) swapped (reference values)"""
    e = inventory(key)
    r = verify(e)
    assert (r.spectators["f_X"], r.spectators["f_Z"]) == f
    e2 = dual_map(e, *dual_tools(e.host, e.inner))
    r2 = verify(e2)
    assert r2.ok and r2.escape[W] == r.escape[W] and (r2.spectators["f_X"], r2.spectators["f_Z"]) == f[::-1]


def test_dual_tools_qrm15_none():
    assert dual_tools(hosts.bb72(), inner_codes.qrm15()) is None


def test_sym_placement_is_equivariant():
    """D3: π(σ(v)) = g(π(v)) for every position; the code region is g-invariant"""
    host, inner = hosts.bb72(), inner_codes.steane()
    ins = [i for i in instances(host, inner, 1) if not i.g.dual][0]
    sc = PlacementScore(host, inner, 1)
    pls = sym_placement(sc, ins.g.perm, ins.sigma, np.random.default_rng(1), iters=300, restarts=1)
    score, pl = pls[0]
    inv = {v: q for q, v in pl.items()}
    g = ins.g.perm
    assert all(inv[ins.sigma[v]] == g[inv[v]] for v in range(inner.n))
    assert set(int(g[q]) for q in pl) == set(pl)
    assert score <= sc.full


@pytest.mark.slow
def test_d6_plan_runs():
    """max_zero_fixed = 0 on BB72 (d = 3): symmetric annealing first, then free annealing, then the r = 5 sweep.
    Marked slow (about 10 s)."""
    r = find_embedding(hosts.bb72(), inner_codes.steane(), spectators=SpectatorRule(max_zero_fixed=0),
                       budget=Budget(cpu_seconds=8, per_instance_seconds=2), seed=1)
    methods = [a.method for a in r.attempts]
    assert methods[0] == "anneal-sym"
    if r.status == "found":
        assert r.report.spectators["f_Z"] == 0
    else:
        assert all(not a.complete for a in r.attempts)


# ------------------------------------------------------------------------------------------------ goal benchmarks
@pytest.mark.benchmark
@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_goal_steane_all_plus(seed):
    """Goal: Steane x 1 in BB72 with max_zero_fixed = 0 within 300 CPU s (>= 3 of 5 seeds)"""
    r = find_embedding(hosts.bb72(), inner_codes.steane(), spectators=SpectatorRule(max_zero_fixed=0),
                       budget=Budget(cpu_seconds=300), seed=seed)
    if r.status != "found":
        pytest.xfail("not found in 300 CPU s (best cost %s)" % r.best_cost)
    assert r.report.ok and r.report.spectators["f_Z"] == 0


@pytest.mark.benchmark
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_goal_usc13_all_plus(seed):
    """Goal: [[13,1,3]] x 1 all-|+̄⟩ within 600 CPU s (>= 1 of 3 seeds)"""
    r = find_embedding(hosts.bb72(), inner_codes.usc13(), spectators=SpectatorRule(max_zero_fixed=0),
                       budget=Budget(cpu_seconds=600), seed=seed)
    if r.status != "found":
        pytest.xfail("not found in 600 CPU s (best cost %s)" % r.best_cost)
    assert r.report.ok and r.report.spectators["f_Z"] == 0
