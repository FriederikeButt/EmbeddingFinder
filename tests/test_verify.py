import itertools

import numpy as np
import pytest

from conftest import KEYS, inventory
from embedfind import Embedding, gf2, hosts, inner_codes
from embedfind.verify import (MODELS, Analysis, check_inner_action, enum_undetected, min_weight,
                              target_representatives, verify)


@pytest.mark.parametrize("key", KEYS)
def test_inventory_verify(key, expected):
    e = inventory(key)
    ex = expected[key]
    r = verify(e)
    assert r.ok and r.partition_ok and r.c1["ok"] and r.c1["stored_targets"]
    # reference values stored with the fixture
    assert (r.spectators["f_X"], r.spectators["f_Z"]) == (ex["spectators"]["plus"], ex["spectators"]["zero"])
    assert r.spectators["other"] == ex["spectators"]["other"] == 0
    for s in "XZ":
        st = ex["stabilizers"][s]
        assert r.dims["preserved_" + s] == st["rank_preserved"] and r.dims["stab_rank_" + s] == st["rank"]
        assert r.dims["gen_ok_" + s] == st["generators_ok"]
        assert r.dims["dim_D" + s] == ex["detector_like_dims"][s]
    assert r.identities["sum_rule"] and r.identities["detector_identity"]["ok"]
    assert r.dims["enum_consistent_esc_Z"] and r.dims["enum_consistent_esc_X"]
    # computed once and frozen
    comp = ex["computed"]
    for mod in MODELS:
        assert list(r.escape[mod]) == comp["models"][mod]["escape"]
    assert list(r.escape["checks+spectators"]) == [3, 3]          # all 14 have escape 3/3 in the W model
    assert [list(t) for t in r.escape_per_target] == comp["models"]["checks+spectators"]["per_target"]
    assert r.c3_strict == comp["c3_strict"]
    assert r.spectators["needs_sign_readout"] == (ex["spectators"]["zero"] > 0)


def test_checks_only_B7_below_3(expected):
    """4 x [[13,1,3]] reaches 3/3 only with spectator readouts, not with checks only"""
    r = verify(inventory("B7"), detectors="checks")
    assert r.escape["checks"] == (2, 2) and not r.ok
    assert verify(inventory("B7")).ok


@pytest.mark.parametrize("key", KEYS)
def test_drawn_targets_reproduced(key, expected):
    """the stored reference X̄ / Z̄ = our representative rule (fewest code qubits, then weight)"""
    e = inventory(key)
    xs, zs, info = target_representatives(e)
    st = e.meta["stored_targets"]
    assert xs == [sorted(x) for x in st["x"]] and zs == [sorted(z) for z in st["z"]]
    assert info == ex_rep(expected[key])


def ex_rep(ex):
    return {s: {"exhaustive": ex["rep_search"][s]["exhaustive"], "dim": ex["rep_search"][s]["dim"]} for s in "XZ"}


@pytest.mark.parametrize("key", ["B1", "B5", "B7", "B8", "F3", "F4", "F5"])
def test_stim_crosscheck(key):
    r = verify(inventory(key), stim_check=True)
    assert r.stim_crosscheck["ok"]
    for mod in ("checks", "checks+spectators"):
        for b in "XZ":
            assert r.stim_crosscheck[mod][b]["deterministic"]


@pytest.mark.slow
@pytest.mark.parametrize("key", KEYS)
def test_stim_crosscheck_all(key):
    assert verify(inventory(key), stim_check=True).stim_crosscheck["ok"]


def test_inner_checks_C2():
    s = check_inner_action(inner_codes.steane())
    assert s["ok"] and s["X_image"] == "+YYYYYYY" and s["Z_image"] == "-ZZZZZZZ"
    q = check_inner_action(inner_codes.qrm15())
    assert q["ok"] and q["stabilizer_weights_mod8"] == [0] and q["logical_action"] == "T^dagger"
    u = check_inner_action(inner_codes.usc13())
    assert u["ok"] and u["stabilizers_preserved"] and u["X_to_Y_class"] and u["Z_to_Z_class"]
    assert u["pauli_frame"] is not None
    assert check_inner_action(inner_codes.rsc9())["ok"] is None


def test_broken_embeddings_fail():
    e = inventory("B1")
    # relabel the Steane copy by a transposition that is not an automorphism: C1 survives (logical = all ones) but the
    # inner stabilizers no longer match the detectors
    c = list(e.copies[0])
    perm = (1, 0, 2, 3, 4, 5, 6)
    assert perm not in set(inner_codes.steane().automorphisms)
    c[0], c[1] = c[1], c[0]
    f = Embedding(e.host, e.inner, [c], e.zero, e.plus, e.bell)
    r = verify(f)
    assert not r.ok
    # turn two Bell pairs into |+>|0> products: escape must drop or C1 fail
    g = Embedding(e.host, e.inner, e.copies, e.zero + (e.bell[0][0],), e.plus + (e.bell[0][1],), e.bell[1:])
    assert verify(g).escape["checks+spectators"] != (3, 3) or not verify(g).c1["ok"]


def test_c3_rejects_weight6_support():
    """C3 strict for Steane in BB72: a 7-set containing a weight-6 stabilizer/logical support is rejected."""
    h = hosts.bb72()
    sup = [int(q) for q in np.flatnonzero(h.HZ[0])]          # a Z check: weight 6, in ker H_X
    extra = [q for q in range(h.n) if q not in sup][0]
    S = sup + [extra]
    rest = [q for q in range(h.n) if q not in S]
    f = Embedding(h, inner_codes.steane(), [S], plus=rest)
    assert verify(f).c3_strict is False


def test_min_weight_matches_bruteforce():
    rng = np.random.default_rng(3)
    for _ in range(15):
        n = 10
        D = rng.integers(0, 2, (4, n)).astype(np.uint8)
        L = rng.integers(0, 2, (2, n)).astype(np.uint8)
        allowed = sorted(rng.choice(n, 8, replace=False).tolist())
        best = None
        for w in range(1, 9):
            for sup in itertools.combinations(allowed, w):
                e = np.zeros(n, int); e[list(sup)] = 1
                if not ((D @ e) % 2).any() and ((L @ e) % 2).any():
                    best = w
                    break
            if best:
                break
        w, wit = min_weight(D, L, allowed, 8)
        assert w == best
        if w:
            e = np.zeros(n, int); e[wit] = 1
            assert not ((D @ e) % 2).any() and ((L @ e) % 2).any() and set(wit) <= set(allowed)
        U = enum_undetected(D, allowed, 3)
        brute = [s for w_ in range(1, 4) for s in itertools.combinations(allowed, w_)
                 if not ((D @ np.bincount(list(s), minlength=n)) % 2).any()]
        assert sorted(U) == sorted(brute)


def test_report_to_dict_roundtrip(tmp_path):
    e = inventory("F4")
    r = verify(e)
    d = r.to_dict()
    assert d["escape"]["checks+spectators"] == [3, 3]
    e.save(tmp_path / "f4.json", report=r)
    import json
    assert json.load(open(tmp_path / "f4.json"))["report"]["ok"] is True
