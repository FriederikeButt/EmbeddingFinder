"""d_t >= 4 search pieces — evaluator weights 3/4 against verify, r_complete(n, d), the lazy-cut enumerator
against brute force, annealer options and validation, the all-ones prune condition, find_embedding validation and
policy; slow / benchmark tests for SAT accepts and the AC1 / AC4 searches."""
import itertools
import os

import numpy as np
import pytest

from conftest import DATA

from embedfind import Budget, Embedding, find_embedding, hosts, inner_codes, verify
from embedfind.anneal.evaluator import Evaluator, cost_of, harm_cost
from embedfind.anneal.run import DEFAULTS, anneal
from embedfind.anneal.state import state_from_embedding
from embedfind.anneal.targeted import prune_applies, prune_ok
from embedfind.sat.lazy import harmful_undetected
from embedfind.sat.model import r_complete

D4 = os.path.join(DATA, "d4")
W = "checks+spectators"


def load(key):
    return Embedding.load(os.path.join(D4, key + ".json"))


@pytest.mark.parametrize("key", ["AC1", "AC2", "AC3", "AC4", "AC4_near", "AC5_near"])
def test_evaluator_counts_equal_verify(key):
    """W model: evaluator h_any[w] (supports flipping some target) = verify harm_counts for w = 1..4, both sides"""
    e = load(key)
    st = state_from_embedding(e)
    ev = Evaluator(e.host, e.inner, e.m, st["place"])
    rx, rz, c1 = ev.evaluate(st, W=(3, 2, 1, 1))
    hc = verify(e, distance=4).harm_counts[W]
    assert c1 == 0
    assert rx["h_any"] == [hc["Z_errors"][w] for w in (1, 2, 3, 4)]
    assert rz["h_any"] == [hc["X_errors"][w] for w in (1, 2, 3, 4)]
    # d_t = 4 cost: zero exactly for the accepted fixtures
    rx3, rz3, _ = ev.evaluate(st, W=DEFAULTS[4]["W"])
    zero = key in ("AC1", "AC2", "AC3", "AC4")
    assert (harm_cost(rx3, rz3, 0, W, DEFAULTS[4]["W"]) == 0) == zero


def test_evaluator_d3_unchanged():
    """W = (3, 1) gives two-weight counts as for d_t = 3 (the accepted d_t = 4 fixtures have no weight <= 2 harm)"""
    e = load("AC5_near")
    st = state_from_embedding(e)
    ev = Evaluator(e.host, e.inner, e.m, st["place"])
    rx, rz, c1 = ev.evaluate(st)
    assert len(rx["h_spec"][0]) == 2 and rz["h_any"] == [0, 1]
    assert cost_of(rx, rz, c1) == 1.0                    # one weight-2 X error (W weight 1)


def test_witnesses_cover_harmful_supports():
    e = load("AC4_near")                                  # one harmful weight-3 X error in W
    st = state_from_embedding(e)
    ev = Evaluator(e.host, e.inner, e.m, st["place"])
    wit = ev.witnesses(st, W, 3)
    assert len(wit) == 1 and len(wit[0]) == 3
    e1 = load("AC1")
    s1 = state_from_embedding(e1)
    assert Evaluator(e1.host, e1.inner, 1, s1["place"]).witnesses(s1, W, 3) == []


def test_r_complete_values():
    """r_complete(n, d) = floor(log2 N) + 1, N = number of supports of weight < d"""
    assert [r_complete(72, d) for d in (3, 4, 5)] == [12, 16, 21]
    assert [r_complete(78, d) for d in (3, 4, 5)] == [12, 17, 21]
    assert [r_complete(162, d) for d in (3, 4, 5)] == [14, 20, 25]
    assert r_complete(72) == 12                           # d = 3 default


def test_harmful_undetected_brute_force():
    rng = np.random.default_rng(1)
    n = 11
    for _ in range(20):
        L = rng.integers(0, 2, (2, n)).tolist()
        G = rng.integers(0, 2, (4, n)).tolist()
        got = set(harmful_undetected(L, G, n, 3, 4, 10 ** 6))
        want = set()
        for w in (3, 4):
            for e in itertools.combinations(range(n), w):
                if all(sum(g[i] for i in e) % 2 == 0 for g in G) and any(sum(x[i] for i in e) % 2 for x in L):
                    want.add(e)
        # active-qubit restriction: a support with an all-zero column reduces to a smaller one and is skipped
        act = {i for i in range(n) if any(v[i] for v in L + G)}
        want = {e for e in want if set(e) <= act}
        assert got == want


def test_anneal_validation():
    e = load("AC1")
    with pytest.raises(ValueError, match="W model only"):
        anneal(e.host, e.inner, 1, distance=5, detectors="checks", cpu_seconds=1)
    with pytest.raises(ValueError, match="d_t - 1 = 3 weights"):
        anneal(e.host, e.inner, 1, distance=4, W=(3, 1), cpu_seconds=1)
    with pytest.raises(ValueError, match="restart_from"):
        anneal(e.host, e.inner, 1, distance=4, restart_from="worst", cpu_seconds=1)
    assert DEFAULTS[4]["W"] == (3.0, 2.0, 1.0) and DEFAULTS[5]["W"] == (30.0, 10.0, 3.0, 1.0)


def test_anneal_labels_only_keeps_placement():
    """init with fix_placement: 2 CPU s on AC4_near, the code qubits never move; result found or not, scope recorded"""
    e = load("AC4_near")
    att, emb, rep = anneal(e.host, e.inner, 1, init=e, fix_placement=True, distance=4, cpu_seconds=2, seed=1,
                           targeted=0.4, restart_from="current")
    assert "labels only (placement of init kept)" in att.restrictions
    assert att.stats["phases"]["FA"]["best_harm"] >= 0
    if emb is not None:
        assert emb.copies == e.copies and rep.ok


def test_prune_condition():
    assert prune_applies(hosts.tcc6(), inner_codes.cc19())                 # colour code in colour code
    assert not prune_applies(hosts.tcc6(), inner_codes.usc(4))             # not self-dual
    st = state_from_embedding(load("AC1"))
    assert prune_ok(st, 4)


def test_find_embedding_validation_d4():
    with pytest.raises(ValueError, match="distance must be 3, 4 or 5"):
        find_embedding(hosts.tcc6(), inner_codes.cc19(), distance=6)
    with pytest.raises(ValueError, match="no embedding can exist"):
        find_embedding(hosts.tcc6(), inner_codes.usc(4), distance=5)
    with pytest.raises(ValueError, match="init must be"):
        find_embedding(hosts.tcc6(), inner_codes.cc19(), 2, distance=4, init=load("AC1"))


def test_find_embedding_d4_small_budget():
    """3 s budget, isolated: not found within budget (never a proof), the attempt records d_t and the plan"""
    r = find_embedding(hosts.tcc6(), inner_codes.cc19(), distance=4, budget=Budget(cpu_seconds=3), seed=1)
    assert r.status in ("found", "not_found_within_budget")
    if r.status == "not_found_within_budget":
        assert r.attempts and all(not a.complete for a in r.attempts)
        assert "escape >= 4" in r.scope


# ------------------------------------------------------------------------------------------------ slow / benchmark
def _roles(e):
    roles = {}
    for q in e.zero:
        roles[q] = "zero"
    for q in e.plus:
        roles[q] = "plus"
    for a, b in e.bell:
        roles[a] = roles[b] = "bell"
    for typ, trs in (("ghz_z", e.ghz_z), ("ghz_x", e.ghz_x)):
        for t in trs:
            for q in t:
                roles[q] = typ
    return roles


@pytest.mark.slow
@pytest.mark.parametrize("key", ["AC1", "AC4"])
def test_sat_accepts_roles_fixed(key):
    """SAT model (d_t = 4, lazy cuts) with placement, roles and Bell pairs fixed: sat and verified (measured:
    AC1 2 s, AC4 100 s with 49 weight-3 cuts).  AC2 / AC3 (r381) time out at 120 s (pysat and kissat): benchmark."""
    from embedfind.sat.run import sat_attempt
    e = load(key)
    ng = max(len(e.ghz_z), len(e.ghz_x))
    att, emb, rep = sat_attempt(e.host, e.inner, e.m, d=4, placement=[list(c) for c in e.copies], fix_roles=_roles(e),
                                fix_pairs=[list(p) for p in e.bell], ghz_slots=ng or None, cpu_limit=120,
                                solver="pysat:cadical195")
    assert att.outcome == "sat" and att.stats["verified"] and rep.ok and rep.escape[W] == (4, 4)


@pytest.mark.benchmark
@pytest.mark.parametrize("key", ["AC2", "AC3"])
def test_sat_accepts_r381(key):
    from embedfind.sat.run import sat_attempt
    e = load(key)
    att, emb, rep = sat_attempt(e.host, e.inner, e.m, d=4, placement=[list(c) for c in e.copies], fix_roles=_roles(e),
                                fix_pairs=[list(p) for p in e.bell], cpu_limit=120, solver="pysat:cadical195")
    if att.outcome != "sat":
        pytest.xfail("%s: %s after %.0f CPU s" % (key, att.outcome, att.cpu_seconds))
    assert att.stats["verified"]


@pytest.mark.benchmark
def test_ac1_find_from_scratch():
    """AC1: d_t = 4, W, default rule, <= 600 CPU s (one seed)"""
    r = find_embedding(hosts.tcc6(), inner_codes.cc19(), distance=4, method="anneal", budget=Budget(cpu_seconds=600),
                       seed=1)
    if r.status != "found":
        pytest.xfail("AC1 not found in 600 CPU s; best cost %s" % r.best_cost)
    assert r.report.ok


@pytest.mark.benchmark
def test_ac4_near_miss_find():
    """AC4 near miss: from the harm-1 state, restart from current, targeted moves, <= 1 200 CPU s"""
    e = load("AC4_near")
    r = find_embedding(e.host, e.inner, distance=4, method="anneal", init=e, budget=Budget(cpu_seconds=1200), seed=1)
    if r.status != "found":
        pytest.xfail("AC4 near miss not found in 1 200 CPU s; best cost %s" % r.best_cost)
    assert r.report.ok


def test_best_state_returned_when_not_found():
    """a not-found annealing result carries its lowest-cost state (not verified) for init= restarts"""
    e = load("AC4_near")
    r = find_embedding(e.host, e.inner, distance=4, method="anneal", init=e, budget=Budget(cpu_seconds=2), seed=1)
    if r.status == "not_found_within_budget":
        assert r.best_state is not None and r.best_state.meta["note"].startswith("annealing best state")
        assert r.best_state.distance == 4 and r.best_cost is not None
        assert "best_state" not in r.attempts[0].to_dict()
