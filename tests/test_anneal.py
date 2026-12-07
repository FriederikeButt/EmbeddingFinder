import numpy as np
import pytest

from conftest import KEYS, inventory
from embedfind import hosts, inner_codes
from embedfind.anneal import Evaluator, anneal, embedding_from_state, harm_cost, state_from_embedding
from embedfind.anneal.moves import Group, is_sym, propose
from embedfind.anneal.state import check_state
from embedfind.symmetry import host_group
from embedfind.verify import verify


@pytest.mark.parametrize("key", KEYS)
def test_evaluator_matches_verify(key):
    """exact cost vs exact verify: W-model cost 0 for all 14; checks-only cost 0 <=> checks-only escape (3, 3);
    f_X / f_Z = numbers of |+̄⟩ / |0̄⟩ spectators (all 14 agree)"""
    E = inventory(key)
    st = state_from_embedding(E)
    check_state(st)
    rx, rz, c1 = Evaluator(E.host, E.inner, E.m, st["place"]).evaluate(st)
    r = verify(E)
    assert c1 == 0 and harm_cost(rx, rz, c1, "checks+spectators") == 0
    assert (harm_cost(rx, rz, c1, "checks") == 0) == (tuple(r.escape["checks"]) == (3, 3))
    assert (rx["f"], rz["f"]) == (r.spectators["f_X"], r.spectators["f_Z"])


@pytest.mark.parametrize("key", ["B2", "F4"])
def test_state_roundtrip(key):
    E = inventory(key)
    assert embedding_from_state(E.host, E.inner, E.m, state_from_embedding(E)).same_roles(E)


def test_moves_keep_state_valid_and_symmetric():
    E = inventory("B3")
    G = host_group(E.host)
    grp = Group([G[252].perm], E.host.n)
    rng = np.random.default_rng(0)
    from embedfind.anneal.moves import random_sym_state
    st = random_sym_state(E.host.n, state_from_embedding(E)["place"], grp, rng)
    for _ in range(400):
        s2, _ = propose(st, rng, grp)
        if s2 is not None:
            check_state(s2)
            assert is_sym(s2, grp)
            st = s2
    for _ in range(400):
        s2, _ = propose(st, rng, None, pmove=True)
        if s2 is not None:
            check_state(s2)
            st = s2


def test_init_solution_is_returned():
    E = inventory("B2")
    att, emb, rep = anneal(E.host, E.inner, 2, init=E, cpu_seconds=10, seed=0)
    assert att.outcome == "found" and rep.ok and emb.same_roles(E)
    assert not att.complete


@pytest.mark.slow
def test_anneal_b1_placement():
    """B1 placement, labels annealed (seed 1: found in 6.6 CPU s)"""
    E = inventory("B1")
    att, emb, rep = anneal(E.host, E.inner, 1, placement=E.copies, cpu_seconds=60, seed=1)
    assert att.outcome == "found" and rep.ok


@pytest.mark.slow
@pytest.mark.parametrize("name", ["steane", "usc13"])
def test_anneal_free_bb72(name):
    """free search in BB72, placement annealed (seed 1: Steane 9.9 s, [[13,1,3]] 8.2 s)"""
    att, emb, rep = anneal(hosts.bb72(), inner_codes.by_name(name), 1, cpu_seconds=90, seed=1)
    assert att.outcome == "found" and rep.ok


@pytest.mark.slow
def test_grow_runs():
    """grow B4 ([[13,1,3]] x 1) to 2 copies: report only (numerical); the old copy and labels outside are kept"""
    E = inventory("B4")
    att, emb, rep = anneal(E.host, E.inner, 2, grow=E, cpu_seconds=20, seed=1)
    assert att.outcome in ("found", "anneal_stop") and att.stats["start"] == "grow"
    if emb is not None:
        assert tuple(emb.copies[0]) == tuple(E.copies[0]) and rep.ok
