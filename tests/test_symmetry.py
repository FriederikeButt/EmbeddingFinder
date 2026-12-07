import os

import numpy as np
import pytest

from conftest import DATA
from embedfind import Embedding, hosts, inner_codes, prefilters
from embedfind.codes.base import low_weight_vectors
from embedfind.symmetry import (Automorphism, host_group, inner_class_reps, instances, logical_action,
                                moves_copies, multi_sigma_reps, nondual_conjugacy_classes, sigma_fits)


@pytest.fixture(scope="module")
def bb72_group():
    return hosts.bb72().known_automorphisms()


def test_bb72_group_identical_to_npz(bb72_group):
    """864 elements, 432 dual, identical in order to tests/data/aut_bb72.npz"""
    ref = np.load(os.path.join(DATA, "aut_bb72.npz"))
    assert len(bb72_group) == 864 and sum(g.dual for g in bb72_group) == 432
    for i, g in enumerate(bb72_group):
        assert np.array_equal(g.perm, ref["perms"][i]) and g.dual == bool(ref["duals"][i])


def test_bb72_named_elements(bb72_group):
    """orders / fixed points read from the npz"""
    want = {0: (2, 0), 158: (3, 0), 252: (3, 9), 254: (3, 0), 255: (3, 9), 288: (2, 4), 433: (2, 0)}
    for i, (o, f) in want.items():
        assert (bb72_group[i].order, bb72_group[i].fixed_points) == (o, f)
    assert np.array_equal(bb72_group[144].perm, np.arange(72)) and not bb72_group[144].dual


def test_group_elements_are_automorphisms(bb72_group):
    h = hosts.bb72()
    for g in bb72_group[::37]:
        assert g.is_automorphism_of(h)


def test_logical_action_identity_and_translations(bb72_group):
    h = hosts.bb72()
    assert np.array_equal(logical_action(bb72_group[144], h), np.eye(12, dtype=np.uint8))
    for g in bb72_group:
        if not g.dual:
            A = logical_action(g, h)
            from embedfind import gf2
            assert gf2.rank(A) == 12
            assert g.acts_trivially_on_logicals(h) == np.array_equal(A, np.eye(12, dtype=np.uint8))


def test_bb72_conjugacy_classes(bb72_group):
    cl = nondual_conjugacy_classes(bb72_group)
    assert sum(len(c) for c in cl) == 864 and len(cl) == 48           # computed (exact, brute force)
    for c in cl:
        assert len({(bb72_group[i].order, bb72_group[i].fixed_points, bb72_group[i].dual) for i in c}) == 1


def test_tricycle_groups():
    sizes = {"tri27": 108, "tri36": 48, "tri48": 512, "tri81": 324, "tri84": 112, "tri108": 144, "tri114": 228}
    for nm, s in sizes.items():
        G = hosts.tricycle(nm).known_automorphisms()
        assert len(G) == s and not any(g.dual for g in G)
    t = hosts.tricycle("tri108k12")             # not stored: translations only
    assert len(t.known_automorphisms()) == t.nG


def test_inner_classes():
    """GL(3,2) has 6 conjugacy classes, GL(4,2) = A8 has 14 (known group theory; computed here)"""
    assert len(inner_class_reps(inner_codes.steane())) == 6
    assert sum(s for _, s in inner_class_reps(inner_codes.steane())) == 168
    assert len(inner_class_reps(inner_codes.qrm15())) == 14
    assert inner_class_reps(inner_codes.qrm15(), dual=True) == []      # Q_X != Q_Z dimensions: no X<->Z exchange
    q = inner_codes.steane()
    for m in (1, 2, 3):
        for sigma, lab in multi_sigma_reps(q, m):
            assert sorted(sigma) == list(range(7 * m))
            QX, QZ, LX, LZ = q.multi(m)
            P = np.zeros_like(QX)
            P[:, list(sigma)] = QX
            from embedfind import gf2
            assert gf2.rank(np.vstack([QX, P])) == gf2.rank(QX)


def test_instances_deterministic_and_pruned(bb72_group):
    h = hosts.bb72()
    a = instances(h, inner_codes.steane(), 2)
    b = instances(h, inner_codes.steane(), 2)
    assert [x.to_dict() for x in a] == [x.to_dict() for x in b] and len(a) > 0
    assert a[0].g.order == 3 and a[0].g.fixed_points > 0
    for ins in a:
        assert sigma_fits(ins.g, ins.sigma) and ins.g.dual == (ins.sigma_label.count("d") > 0 or ins.g.dual)
    # translation obstruction (tri27: every translation is trivial on the logicals): no copy-moving σ for them
    t = hosts.tricycle("tri27")
    for ins in instances(t, inner_codes.steane(), 2, reduce=False):
        if ins.g.acts_trivially_on_logicals(t):
            assert not moves_copies(ins.sigma, 7)


def test_translation_cycling_pruned_bb72():
    """a translation-cycling ansatz for 2 copies is pruned, not SAT -- in BB72 only where the translation
    acts trivially on the logicals; in BB72 none does, so the only trivial element is the
    identity (computed)"""
    h = hosts.bb72()
    G = h.known_automorphisms()
    triv = [i for i, g in enumerate(G) if not g.dual and g.acts_trivially_on_logicals(h)]
    assert triv == [144]


def test_weight6_supports_bb72():
    """120 weight-6 vectors per side (36 checks + 84 logicals), 228 distinct supports"""
    h = hosts.bb72()
    Z6 = low_weight_vectors(h.HX, 6)            # Z-type: ker H_X
    X6 = low_weight_vectors(h.HZ, 6)
    assert len(Z6) == len(X6) == 120
    from embedfind import gf2
    nstab = sum(gf2.in_span(np.bincount(s, minlength=72), h.HZ) for s in Z6)
    assert nstab == 36
    assert len(set(Z6) | set(X6)) == 228


def test_prefilters():
    h, q = hosts.bb72(), inner_codes.steane()
    assert not prefilters.distance_cap(q, 3)["fires"] and prefilters.distance_cap(q, 4)["fires"]
    assert prefilters.size(h, inner_codes.qrm15(), 5)["fires"] and not prefilters.size(h, q, 10)["fires"]
    sup = [int(i) for i in np.flatnonzero(h.HZ[0])]
    region = sup + [[i for i in range(72) if i not in sup][0]]
    assert prefilters.c3_strict(h, q, region)["fires"]


def test_joint_full_lift_not_needed_B3():
    """B3: 3 x Steane in BB72 with joint X preservation rank 7 < 9 and escape 3/3: a joint full lift is not necessary"""
    from conftest import inventory
    from embedfind.verify import verify
    e = inventory("B3")
    r = verify(e)
    assert r.ok and r.dims["preserved_X"] == 7 and r.dims["dim_DX_copy"] == [3, 3, 3]
