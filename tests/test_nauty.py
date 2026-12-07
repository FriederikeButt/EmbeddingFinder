"""Automatic host groups — nauty Tanner-graph groups against the stored tricycle groups
and the BB affine family, generator-based conjugacy classes, host_group sources, the networkx fallback, closure
truncation, JSON generators."""
import numpy as np
import pytest

from embedfind import Code, hosts, inner_codes
from embedfind.io import host_from_spec, host_spec
from embedfind.symmetry import (bb_affine_family, close_group, group_generators, host_group, instances,
                                is_automorphism, nauty_group, nondual_conjugacy_classes,
                                nondual_conjugacy_classes_bruteforce, tricycle_group)

pytest.importorskip("pynauty")


def key(a):
    return tuple(int(x) for x in a.perm), bool(a.dual)


@pytest.mark.parametrize("name,order", [("tri27", 108), ("tri36", 48), ("tri48", 512)])
def test_nauty_equals_stored_tricycle_group(name, order):
    h = hosts.host(name)
    r = nauty_group(h)
    assert r.complete and r.source == "nauty" and len(r.elements) == order
    assert set(map(key, r.elements)) == set(map(key, tricycle_group(h)))
    assert all(not a.dual for a in r.elements)


def test_bb72_nauty_equals_affine_family():
    h = hosts.bb72()
    r = nauty_group(h)
    assert r.complete and len(r.elements) == 864 and r.stats["nauty_order"] == 864
    assert set(map(key, r.elements)) == set(map(key, bb_affine_family(h)))


def test_conjugacy_classes_by_generators_bb72():
    G = bb_affine_family(hosts.bb72())
    c = nondual_conjugacy_classes(G)
    assert len(c) == 48 and c == nondual_conjugacy_classes_bruteforce(G)


def test_host_group_sources():
    bb = hosts.bb72()
    plain = Code(bb.HX, bb.HZ, name="bb72_as_matrices")
    assert host_group(plain, source="catalog") == []
    g = host_group(plain)                                          # auto: nauty for a plain Code
    assert len(g) == 864 and set(map(key, g)) == set(map(key, bb_affine_family(bb)))
    assert [key(a) for a in host_group(bb)] == [key(a) for a in bb_affine_family(bb)]   # BB keeps its indices
    assert len(host_group(bb, source="nauty")) == 864
    with pytest.raises(ValueError):
        host_group(bb, source="magic")
    # instances work unchanged on the nauty group of a plain Code
    assert len(instances(plain, inner_codes.steane(), 1)) == len(instances(bb, inner_codes.steane(), 1))


@pytest.mark.parametrize("q", ["steane", "rsc9", "usc13"])
def test_networkx_fallback_equals_nauty_small(q):
    c = inner_codes.by_name(q)
    code = Code(c.QX, c.QZ, name=q)
    a, b = nauty_group(code), nauty_group(code, backend="networkx")
    assert a.complete and b.complete and b.source == "networkx"
    assert set(map(key, a.elements)) == set(map(key, b.elements))


@pytest.mark.slow
def test_networkx_fallback_tri27():
    """about 23 s"""
    h = hosts.host("tri27")
    r = nauty_group(h, backend="networkx")
    assert r.source == "networkx" and r.complete and len(r.elements) == 108
    assert set(map(key, r.elements)) == set(map(key, tricycle_group(h)))
    assert len(close_group([key(a) for a in r.generators], h.n)[0]) == 108


def test_closure_truncation_flagged():
    h = hosts.bb72()
    r = nauty_group(h, max_elements=100)
    assert not r.complete and len(r.elements) == 100 and "not a group" in r.note
    assert host_group(Code(h.HX, h.HZ), max_elements=100) == []      # truncated: no class reduction, no group


def test_group_generators_and_json_roundtrip():
    bb = hosts.bb72()
    plain = Code(bb.HX, bb.HZ, name="m72")
    plain.automorphisms = tuple(nauty_group(plain).elements)
    gens = group_generators(list(plain.automorphisms))
    assert 1 <= len(gens) <= 10
    d = host_spec(plain)
    assert len(d["automorphism_generators"]) == len(gens)
    h2 = host_from_spec(d)
    assert set(map(key, h2.automorphisms)) == set(map(key, plain.automorphisms))
    d["automorphism_generators"][0][0] = list(range(1, 72)) + [0]
    with pytest.raises(ValueError, match="not an automorphism"):
        host_from_spec(d)


@pytest.mark.slow
@pytest.mark.parametrize("name,order", [("tri81", 324), ("tri84", 112), ("tri108", 144), ("tri114", 228)])
def test_nauty_equals_stored_tricycle_group_large(name, order):
    h = hosts.host(name)
    r = nauty_group(h)
    assert r.complete and len(r.elements) == order
    assert set(map(key, r.elements)) == set(map(key, tricycle_group(h)))


@pytest.mark.slow
@pytest.mark.parametrize("name,order,duals", [("tcc6", 864, 432), ("cp70", 70, 35), ("r381", 156, 78),
                                              ("sd48e", 96, 48)])
def test_nauty_groups_new_hosts(name, order, duals):
    """reference values; every element of a sample of 200 passes the exact test; cp70: no non-identity non-dual
    element with a fixed qubit, nauty finds no more than the 70 affine elements"""
    h = hosts.host(name)
    r = nauty_group(h)
    assert r.complete and len(r.elements) == order and sum(a.dual for a in r.elements) == duals
    rng = np.random.default_rng(0)
    for i in rng.choice(len(r.elements), min(200, len(r.elements)), replace=False):
        a = r.elements[i]
        assert is_automorphism(a.perm, h.HX, h.HZ, a.dual)
    if name == "cp70":
        assert not any((not a.dual) and 0 < a.fixed_points < h.n for a in r.elements)
        assert set(map(key, r.elements)) == set(map(key, bb_affine_family(h)))
