"""verify at d_t >= 4 against frozen reference numbers (tests/data/d4),
schema /1 <-> /2, the new inner codes and hosts, distance validation, enumeration, and the isolation guard."""
import itertools
import json
import os

import numpy as np
import pytest

from conftest import DATA, inventory

from embedfind import Embedding, gf2, hosts, inner_codes, verify
from embedfind.io import SCHEMA, embedding_from_dict, embedding_to_dict
from embedfind.verify import enum_undetected, harm_counts_by_weight, resolve_distance

D4 = os.path.join(DATA, "d4")
EXP = json.load(open(os.path.join(D4, "expected_d4.json")))["cases"]
ACCEPT = ["AC1", "AC2", "AC2_annt", "AC3", "AC4", "AC7"]
W = "checks+spectators"


def load(key):
    return Embedding.load(os.path.join(D4, key + ".json"))


@pytest.fixture(scope="module")
def reports():
    out = {}
    for key in EXP:
        e = load(key)
        out[key] = (e, verify(e), verify(e, detectors="checks"))
    return out


def counts(e):
    c = e.counts()
    return dict(zero=c["zero"], plus=c["plus"], bell=c["pairs"], ghzZ=c["ghzZ"], ghzX=c["ghzX"])


@pytest.mark.parametrize("key", list(EXP))
def test_fixture_meta(key):
    e = load(key)
    assert e.distance == EXP[key]["distance"] and e.detectors == W
    assert e.meta["source_md5"] == EXP[key]["md5"]


@pytest.mark.parametrize("key", ACCEPT)
def test_accept_numbers(key, reports):
    """W and checks escape (joint or per target), f_X, f_Z, n_bad_w4 and role counts reproduce the reference values"""
    e, r, rc = reports[key]
    ex = EXP[key]["expected"]
    assert r.distance == EXP[key]["distance"] and r.ok
    assert list(r.escape[W]) == ex["W"]
    if "checks" in ex:
        assert list(r.escape["checks"]) == ex["checks"]
    if "W_per_target" in ex:
        assert [t[0] for t in r.escape_per_target] == ex["W_per_target"]["Z_errors"]
        assert [t[1] for t in r.escape_per_target] == ex["W_per_target"]["X_errors"]
        assert [t[0] for t in rc.escape_per_target] == ex["checks_per_target"]["Z_errors"]
        assert [t[1] for t in rc.escape_per_target] == ex["checks_per_target"]["X_errors"]
    assert (r.spectators["f_X"], r.spectators["f_Z"]) == (ex["f_X"], ex["f_Z"])
    hc = r.harm_counts[W]
    w4 = 4 if EXP[key]["distance"] >= 4 else None
    for side in ("Z_errors", "X_errors"):
        assert hc[side][w4] == ex["n_bad_w4"][side]
        assert all(hc[side][w] == 0 for w in range(1, EXP[key]["distance"]) if w <= 4)
    assert counts(e) == ex["counts"]
    assert r.dims["enum_consistent_esc_Z"] and r.dims["enum_consistent_esc_X"]
    assert r.c2["ok"] is True


def test_ac7_escape5(reports):
    e, r, _ = reports["AC7"]
    assert r.distance == 5 and r.inner_distance == 5 and list(r.escape[W]) == [5, 5] and r.ok
    assert verify(e, distance=4).ok


def test_ac4_readouts(reports):
    """checks+readouts with the stored C70 readout supports: all readouts in F, escape 4/4 (esc_with_chosen)"""
    e, _, _ = reports["AC4"]
    ex = EXP["AC4"]["expected"]
    assert [len(e.readouts_x), len(e.readouts_z)] == ex["n_readouts"]
    r = verify(e, detectors="checks+readouts")
    assert list(r.escape["checks+readouts"]) == ex["checks+readouts"] and r.ok
    assert not any("not all in the fixed group" in n for n in r.notes)


def test_ac4_near_miss(reports):
    e, r, _ = reports["AC4_near"]
    ex = EXP["AC4_near"]["expected"]
    hc = r.harm_counts[W]
    assert [hc["Z_errors"][w] for w in (1, 2, 3)] == ex["harmful_w1_3"]["Z_errors"]
    assert [hc["X_errors"][w] for w in (1, 2, 3)] == ex["harmful_w1_3"]["X_errors"]
    assert not r.ok and counts(e) == ex["counts"]


def test_ac5_near_miss(reports):
    """Near miss AC5: W (3, 2), harmful Z {3: 2}, X {2: 1, 3: 5}; ok False at d_t = 4, True at d_t = 2"""
    e, r, _ = reports["AC5_near"]
    ex = EXP["AC5_near"]["expected"]
    assert list(r.escape[W]) == ex["W"] and not r.ok
    hc = r.harm_counts[W]
    for side, key in (("Z_errors", "bad_Z_errors"), ("X_errors", "bad_X_errors")):
        assert {str(w): hc[side][w] for w in (1, 2, 3)} == ex[key]
    assert (r.spectators["f_X"], r.spectators["f_Z"]) == (ex["f_X"], ex["f_Z"])
    assert counts(e) == ex["counts"]
    assert verify(e, distance=2).ok and not verify(e, distance=3).ok
    assert e.inner.name == "usc25" and r.c2["ok"] is True


def test_annt_same_roles():
    assert load("AC2_annt").same_roles(load("AC2"))


# ------------------------------------------------------------------------------------------------ schema
def test_schema_v1_files_load_as_d3():
    e = inventory("B1")
    assert e.distance == 3 and e.detectors == W
    r = verify(e)
    assert r.distance == 3 and r.ok


@pytest.mark.parametrize("key", ["AC4", "AC5_near", "AC7"])
def test_schema_v2_round_trip(key):
    e = load(key)
    d = embedding_to_dict(e, report=verify(e))
    assert d["schema"] == SCHEMA == "embedfind.embedding/2"
    assert d["report_summary"]["distance"] == e.distance and "embedfind_version" in d["report_summary"]
    e2 = embedding_from_dict(json.loads(json.dumps(d)))
    assert e2.same_roles(e) and e2.distance == e.distance and e2.detectors == e.detectors
    assert e2.readouts_x == e.readouts_x and e2.readouts_z == e.readouts_z
    assert e2.inner is e.inner          # catalog code recognised (cc19 / usc25)


def test_schema_custom_inner_keeps_pattern_and_coords():
    e = load("AC1")
    d = embedding_to_dict(e)
    d["inner"]["name"] = "not_in_catalog"
    e2 = embedding_from_dict(d)
    assert e2.inner.check.pattern == inner_codes.cc19().check.pattern
    assert e2.inner.coords == inner_codes.cc19().coords
    assert verify(e2).c2["ok"] is True


def test_schema_host_generators_round_trip():
    """host.automorphism_generators: written for user-supplied automorphisms (a generating set of the group,
    closed again on load), re-verified on load"""
    from embedfind.io import host_from_spec, host_spec
    from embedfind.symmetry import host_group, is_automorphism
    h = hosts.tricycle("tri27")
    g = host_group(h)
    h.automorphisms = tuple(g)
    hs = json.loads(json.dumps(host_spec(h)))
    assert 1 <= len(hs["automorphism_generators"]) < len(g)
    back = host_from_spec(hs)
    assert set(tuple(a.perm) for a in back.automorphisms) == set(tuple(a.perm) for a in g)
    swap = list(range(h.n))
    swap[0], swap[1] = 1, 0
    assert not is_automorphism(swap, h.HX, h.HZ, False)
    hs["automorphism_generators"][0] = [swap, False]
    with pytest.raises(ValueError, match="not an automorphism"):
        host_from_spec(hs)
    assert host_spec(hosts.tricycle("tri27")).get("automorphism_generators") is None


def test_bad_schema_rejected():
    d = embedding_to_dict(load("AC1"))
    d["schema"] = "embedfind.embedding/3"
    with pytest.raises(ValueError, match="schema"):
        embedding_from_dict(d)


# ------------------------------------------------------------------------------------------------ distance rules
def test_resolve_distance():
    e = inventory("B1")                      # Steane, d_Q = 3
    assert resolve_distance(e) == 3 and resolve_distance(e, 2) == 3 - 1
    for bad in (1, 4, 6):
        with pytest.raises(ValueError, match="d_t"):
            verify(e, distance=bad)
    a7 = load("AC7")
    assert resolve_distance(a7) == 5
    with pytest.raises(ValueError):
        verify(a7, distance=6)


# ------------------------------------------------------------------------------------------------ inner codes, hosts
def test_cc19():
    q = inner_codes.cc19()
    assert (q.n, q.d) == (19, 5) and q.exact_distance() == (5, 5)
    assert len(q.automorphisms) == 41472
    assert inner_codes.by_name("cc666_19") is q
    from embedfind.verify import check_inner_action
    assert check_inner_action(q)["ok"] is True
    from dataclasses import replace
    from embedfind.codes.inner import CheckSpec
    assert check_inner_action(replace(q, check=CheckSpec("transversal_HXY", True)))["ok"] is False
    B = [p for p, (a, b) in enumerate(_tri(q)) if (a - b - 1) % 3 == 2]          # sublattice B of the cc19 lattice
    assert [p for p in range(19) if q.check.pattern[p]] == B


def _tri(q):
    """triangular (a, b) of the cc19 positions (enumeration order of inner_codes.cc19)"""
    return [(a, b) for a in range(7) for b in range(7 - a) if (a - b - 1) % 3 != 0]


def test_usc():
    assert inner_codes.usc(3) is inner_codes.usc13()
    u4 = inner_codes.usc(4)
    assert (u4.n, u4.d, u4.name) == (25, 4, "usc25") and u4.exact_distance() == (4, 4)
    assert len(u4.automorphisms) == 4
    from embedfind.verify import check_inner_action
    assert check_inner_action(u4)["ok"] is True
    u5 = inner_codes.usc(5)
    assert (u5.n, u5.d) == (41, 5) and check_inner_action(u5)["ok"] is True


@pytest.mark.parametrize("name", ["tcc6", "tcc9", "cp70", "r381", "sd66", "sd80", "sd96"])
def test_new_hosts(name):
    h = hosts.host(name)
    assert (h.n, h.k) == hosts.PUBLISHED[name][:2]
    if name != "cp70":
        assert np.array_equal(h.HX, h.HZ)                  # self-dual
    assert hosts.sdbb(3, 13, (0, 1, 16, 20)).fingerprint() == hosts.r381().fingerprint()


# ------------------------------------------------------------------------------------------------ enumeration
def test_enum_undetected_matches_brute_force():
    rng = np.random.default_rng(3)
    for trial in range(4):
        n = 11
        D = rng.integers(0, 2, (3 + trial, n)).astype(np.uint8)
        allowed = sorted(rng.choice(n, 9, replace=False).tolist())
        for wmax in (2, 3, 4):
            got = set(enum_undetected(D, allowed, wmax))
            ref = set()
            for w in range(1, wmax + 1):
                for e in itertools.combinations(allowed, w):
                    v = np.zeros(n, np.int64)
                    v[list(e)] = 1
                    if not ((D.astype(np.int64) @ v) % 2).any():
                        ref.add(e)
            assert got == ref
        x = rng.integers(0, 2, n).astype(np.uint8)
        hc = harm_counts_by_weight(D, allowed, [x], 4)
        assert sum(hc.values()) == sum(1 for e in ref if int(x[list(e)].sum()) % 2 == 1)


def test_inventory_harm_counts_d3(expected):
    """d_t = 3 fixtures: harm counts exist up to weight 3, zero below 3, and W escape is unchanged"""
    for key in ("B1", "B3", "F4"):
        r = verify(inventory(key))
        assert list(r.escape[W]) == expected[key]["computed"]["models"][W]["escape"]
        hc = r.harm_counts[W]
        assert set(hc["Z_errors"]) == {1, 2, 3} and hc["Z_errors"][1] == hc["Z_errors"][2] == 0


# ------------------------------------------------------------------------------------------------ isolation
def test_run_isolated_ok_and_progress():
    from embedfind.isolate import _selftest_echo, run_isolated
    ev = []
    r = run_isolated(_selftest_echo, {"a": 1}, cpu_seconds=30, progress=ev.append, progress_kw="progress")
    assert r.status == "ok" and r.value == {"a": 1} and ev == [{"step": 1}, {"step": 2}]
    assert "plain output line" in r.log


def test_run_isolated_error():
    from embedfind.isolate import _selftest_raise, run_isolated
    r = run_isolated(_selftest_raise, cpu_seconds=30)
    assert r.status == "error" and "boom" in r.error


def test_run_isolated_cpu_limit_kills_busy_loop():
    """RLIMIT_CPU covers the whole child: a busy loop is killed at the limit (2 CPU s)"""
    from embedfind.isolate import _selftest_busy, run_isolated
    r = run_isolated(_selftest_busy, cpu_seconds=2)
    assert r.status == "cpu_limit" and r.value is None and 1.5 <= r.cpu_seconds <= 8


def test_run_isolated_watchdog_kills_syscall_loop():
    """a load that macOS RLIMIT_CPU does not stop (tight process_time() loop) is killed by the CPU watchdog"""
    from embedfind.isolate import _selftest_busy_syscalls, run_isolated
    r = run_isolated(_selftest_busy_syscalls, cpu_seconds=1, poll=0.5, grace=1)
    assert r.status == "cpu_limit" and r.cpu_seconds <= 8


def test_run_isolated_rejects_local_function():
    from embedfind.isolate import run_isolated
    with pytest.raises(ValueError):
        run_isolated(lambda: 1, cpu_seconds=5)


# ------------------------------------------------------------------------------------------------ slow
@pytest.mark.slow
def test_stim_crosscheck_ac1():
    """stim: noisy-preparation escape circuit of AC1 is deterministic and its DEM fault distance (exhaustive to
    weight 3) equals the qubit-level value: > 3 in W (escape 4), 2 in the checks model"""
    e = load("AC1")
    r = verify(e, stim_check=True)
    sc = r.stim_crosscheck
    assert sc["ok"] and r.ok
    for b in ("X", "Z"):
        assert sc["checks+spectators"][b]["fd_noisy_prep"] is None and sc["checks"][b]["fd_noisy_prep"] == 2
