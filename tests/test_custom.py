"""Custom inner codes — InnerCode.from_matrices / from_supports / load / save,
validation errors, derivations (logicals, distances, check spec, automorphisms), inner_isomorphism, catalog matching,
rsc(d), and custom codes inside embeddings (relabelled fixture verifies to the same numbers)."""
import json
import os

import numpy as np
import pytest

from conftest import DATA

from embedfind import CheckSpec, Embedding, InnerCode, gf2, hosts, inner_codes, verify
from embedfind.codes.inner import _rsc_matrices
from embedfind.io import embedding_from_dict, embedding_to_dict
from embedfind.verify import check_inner_action

W = "checks+spectators"
steane, usc13, rsc9, qrm15, cc19 = (inner_codes.steane, inner_codes.usc13, inner_codes.rsc9, inner_codes.qrm15,
                                    inner_codes.cc19)


def fm(*a, **kw):
    return InnerCode.from_matrices(*a, **kw)


def relabel(q, pi):
    """matrices of q with position p moved to pi[p]"""
    out = []
    for M in (q.QX, q.QZ, q.LX, q.LZ):
        P = np.zeros_like(M)
        P[:, list(pi)] = M
        out.append(P)
    return out


PI7 = (3, 6, 0, 5, 1, 4, 2)


# ------------------------------------------------------------------------------------------------ validation (§4.2)
def test_validation_errors():
    S = steane()
    Q = S.QX
    with pytest.raises(ValueError, match="entries other than 0/1"):
        fm(Q * 2, Q)
    with pytest.raises(ValueError, match="columns"):
        fm(Q, Q[:, :6])
    bad = Q.copy()
    bad[0, 0] ^= 1                                    # weight-3 X check anticommutes with Z checks
    with pytest.raises(ValueError, match="anticommuting pairs"):
        fm(bad, Q)
    with pytest.raises(ValueError, match=r"k = n - rk Q_X - rk Q_Z = 7 - 2 - 3 = 2"):
        fm(Q[:2], Q)
    one = np.ones(7, np.uint8)
    w = np.zeros(7, np.uint8)
    w[0] = 1
    with pytest.raises(ValueError, match="LX is not orthogonal to Q_Z"):
        fm(Q, Q, LX=w)
    with pytest.raises(ValueError, match="LZ is not orthogonal to Q_X"):
        fm(Q, Q, LZ=w)
    with pytest.raises(ValueError, match="LX lies in the row space of Q_X"):
        fm(Q, Q, LX=Q[0])
    with pytest.raises(ValueError, match="LZ lies in the row space of Q_Z"):
        fm(Q, Q, LZ=Q[1])
    with pytest.raises(ValueError, match="length 6"):
        fm(Q, Q, LX=one[:6])
    # L_X . L_Z = 1 is checked too, but for k = 1 it follows from the four checks above (ker Q_Z / rs Q_X and
    # ker Q_X / rs Q_Z are one-dimensional and paired nondegenerately), so no input reaches that error.
    U = usc13()
    assert fm(U.QX, U.QZ, LX=U.LX[0], LZ=U.LZ[0] ^ U.QZ[0]).n == 13          # another Z̄ representative is accepted
    with pytest.raises(ValueError, match="labels are not unique"):
        fm(Q, Q, labels=[1, 2, 3, 4, 5, 6, 6])
    with pytest.raises(ValueError, match="labels has 6 entries"):
        fm(Q, Q, labels=[1, 2, 3, 4, 5, 6])
    with pytest.raises(ValueError, match="coords has 2 entries"):
        fm(Q, Q, coords=[(0, 0), (1, 1)])
    with pytest.raises(ValueError, match=r"given d = 4, computed distance 3 \(d_X = 3, d_Z = 3\)"):
        fm(Q, Q, d=4)
    with pytest.raises(ValueError, match="requested check 'transversal_T' failed"):
        fm(Q, Q, check="transversal_T")               # Steane: X stabilizer weight 4 != 0 mod 8
    with pytest.raises(ValueError, match="requested check 'fold_HXY' failed"):
        fm(rsc9().QX, rsc9().QZ, check="fold_HXY")
    with pytest.raises(ValueError, match="pattern must be 7 entries"):
        fm(Q, Q, pattern=[0, 1])
    with pytest.raises(ValueError, match="check must be"):
        fm(Q, Q, check="magic")
    with pytest.raises(ValueError, match="does not preserve"):
        fm(Q, Q, automorphisms=[(1, 0, 2, 3, 4, 5, 6)])


def test_zero_rows_dropped_dependent_rows_kept():
    Q = steane().QX
    Qz = np.vstack([Q, np.zeros((1, 7), np.uint8)])
    Qd = np.vstack([Q, Q[0] ^ Q[1]])
    c = fm(Qz, Qd, match_catalog=False, automorphisms=None)
    assert "zero rows dropped: 0 of Q_X, 0 of Q_Z" not in c.notes
    assert "zero rows dropped: 1 of Q_X, 0 of Q_Z" in c.notes and c.QX.shape == (3, 7)
    assert any("dependent rows kept: Q_X 3 rows (rank 3), Q_Z 4 rows (rank 3)" in n for n in c.notes)
    assert c.QZ.shape == (4, 7)


# ------------------------------------------------------------------------------------------------ derivations (§4.3)
def test_steane_derivation():
    S = steane()
    c = fm(S.QX, S.QZ, match_catalog=False)
    assert c.d == 3 and c.distances == (3, 3)
    assert c.check.kind == "transversal_HXY" and c.check.pattern is None          # a = 0: all S
    assert len(c.automorphisms) == 168 and c.automorphisms_complete
    assert c.name.startswith("custom[[7,1,3]]-") and len(c.name) == len("custom[[7,1,3]]-") + 8
    assert np.array_equal(c.LX, c.LZ) and int(c.LX.sum()) == 3                    # minimum-weight X̄, Z̄ = X̄
    assert c.full_lift == (False, False)
    m = fm(S.QX, S.QZ)
    assert m.name == "steane" and len(m.automorphisms) == 168
    assert any("identity" in n for n in m.notes)


def test_usc_derivations():
    for c0 in (usc13(), inner_codes.usc(4)):
        c = fm(c0.QX, c0.QZ, c0.LX, c0.LZ, match_catalog=False, coords=c0.coords)
        assert c.d == c0.d and c.distances == (c0.d, c0.d)
        assert c.check.kind == "fold_HXY" and check_inner_action(c)["ok"]
        assert len(c.automorphisms) == len(c0.automorphisms) == 4 and c.automorphisms_complete
        assert set(c.automorphisms) == set(c0.automorphisms)
        assert c.coords == tuple(tuple(map(float, x)) for x in c0.coords)
    assert inner_codes.usc(3) is usc13()


def test_cc19_derivation():
    C = cc19()
    c = fm(C.QX, C.QZ, match_catalog=False, automorphisms=None)
    assert c.d == 5 and c.distances == (5, 5)
    assert c.check.kind == "transversal_HXY" and c.check.pattern is not None and check_inner_action(c)["ok"]
    # the A/B split of the catalogue code is another solution of the same system: verified as given
    p = fm(C.QX, C.QZ, match_catalog=False, automorphisms=None, pattern=C.check.pattern)
    assert p.check.pattern == C.check.pattern
    m = fm(C.QX, C.QZ, C.LX, C.LZ)
    assert m.name == "cc19" and len(m.automorphisms) == 41472 and m.automorphisms_complete
    assert m.check.pattern == C.check.pattern                     # identity match keeps the catalog pattern


def test_rsc_and_qrm15_derivations():
    R = rsc9()
    c = fm(R.QX, R.QZ, R.LX, R.LZ, match_catalog=False)
    assert c.d == 3 and c.check.kind == "none" and len(c.automorphisms) == 32
    QX, QZ, LX, LZ, _ = _rsc_matrices(3)
    assert all(np.array_equal(a, b) for a, b in ((QX, R.QX), (QZ, R.QZ), (LX, R.LX), (LZ, R.LZ)))
    assert inner_codes.rsc(3) is R
    r4 = inner_codes.rsc(4)
    assert r4.n == 16 and r4.d == 4 and r4.distances == (4, 4) and r4.automorphisms_complete
    Q = qrm15()
    c = fm(Q.QX, Q.QZ, Q.LX, Q.LZ, match_catalog=False, automorphisms=None)
    assert c.check.kind == "transversal_T" and c.distances == (7, 3) and c.d == 3
    m = fm(Q.QX, Q.QZ, Q.LX, Q.LZ)
    assert m.name == "qrm15" and len(m.automorphisms) == 20160 and m.check.kind == "transversal_T"


def test_usc41_uses_nauty_subgroup():
    pytest.importorskip("pynauty")
    U = inner_codes.usc(5)
    c = fm(U.QX, U.QZ, U.LX, U.LZ, match_catalog=False)
    assert c.distances == (5, 5) and any("by SAT" in n for n in c.notes)
    assert c.check.kind == "fold_HXY" and check_inner_action(c)["ok"]
    assert not c.automorphisms_complete and set(c.automorphisms) == set(U.automorphisms)


# ------------------------------------------------------------------------------------------------ isomorphism
def test_inner_isomorphism_and_relabelled_match():
    S = steane()
    QX, QZ, LX, LZ = relabel(S, PI7)
    c = fm(QX, QZ, LX, LZ, labels="abcdefg")
    assert c.name == "steane" and c.labels == tuple("abcdefg")
    sigma = inner_codes.inner_isomorphism(c, S)
    assert sigma is not None
    assert set(c.automorphisms) == set(inner_codes.inner_automorphisms(QX, QZ))
    assert inner_codes.inner_isomorphism(S, S) == tuple(range(7))
    assert inner_codes.inner_isomorphism(S, qrm15()) is None
    assert inner_codes.inner_isomorphism(rsc9(), usc13()) is None
    # relabelled usc13: fold transported and verified, 4 automorphisms carried over
    pi13 = tuple(np.random.default_rng(3).permutation(13).tolist())
    QX, QZ, LX, LZ = relabel(usc13(), pi13)
    u = fm(QX, QZ, LX, LZ)
    assert u.name == "usc13" and u.check.kind == "fold_HXY" and check_inner_action(u)["ok"]
    assert set(u.automorphisms) == set(inner_codes.inner_automorphisms(QX, QZ))
    # relabelled cc19: pattern transported, group transported (41 472), check verified
    pi19 = tuple(np.random.default_rng(5).permutation(19).tolist())
    QX, QZ, LX, LZ = relabel(cc19(), pi19)
    k = fm(QX, QZ, LX, LZ)
    assert k.name == "cc19" and len(k.automorphisms) == 41472 and check_inner_action(k)["ok"]
    assert all(k.check.pattern[pi19[p]] == cc19().check.pattern[p] for p in range(19))


def test_name_hash_stable_and_given_name_wins():
    R = rsc9()
    a = fm(R.QX, R.QZ, match_catalog=False, automorphisms=None)
    b = fm(R.QX[::-1], R.QZ, match_catalog=False, automorphisms=None)        # same row space, other row order
    assert a.name == b.name
    assert fm(R.QX, R.QZ, name="mine").name == "mine"
    assert fm(R.QX, R.QZ).name == "rsc9"


# ------------------------------------------------------------------------------------------------ supports, files
def test_from_supports_equals_from_matrices():
    H = [[0, 2, 4, 6], [1, 2, 5, 6], [3, 4, 5, 6]]
    c = InnerCode.from_supports(7, H, H, LX=range(7), LZ=range(7))
    assert c.name == "steane" and np.array_equal(c.QX, steane().QX) and int(c.LX.sum()) == 7
    with pytest.raises(ValueError, match="outside 0..6"):
        InnerCode.from_supports(7, [[0, 7]], H)


def test_save_load_roundtrip(tmp_path):
    pi19 = tuple(np.random.default_rng(5).permutation(19).tolist())
    QX, QZ, LX, LZ = relabel(cc19(), pi19)
    k = fm(QX, QZ, LX, LZ, name="my19", coords=[(float(i), 0.0) for i in range(19)])
    p = tmp_path / "k.json"
    k.save(p)
    d = json.load(open(p))
    assert d["inner"]["automorphisms_complete"] and len(d["inner"]["automorphism_generators"]) <= 20
    k2 = InnerCode.load(p)
    assert k2.name == "my19" and set(k2.automorphisms) == set(k.automorphisms) and k2.automorphisms_complete
    assert k2.check.pattern == k.check.pattern and k2.coords == k.coords and k2.distances == (5, 5)
    q = tmp_path / "k.npz"
    k.save(q)
    k3 = InnerCode.load(q)
    assert k3.name == "my19" and np.array_equal(k3.QX, k.QX) and len(k3.automorphisms) == 41472
    # catalog code stays the catalog object
    s = tmp_path / "s.json"
    steane().save(s)
    assert InnerCode.load(s) is steane()
    assert "automorphism_generators" not in json.load(open(s))["inner"]
    # a tampered generator is rejected
    d["inner"]["automorphism_generators"][0] = list(range(1, 19)) + [0]
    json.dump(d, open(p, "w"))
    with pytest.raises(ValueError, match="stored automorphism generator"):
        InnerCode.load(p)


# ------------------------------------------------------------------------------------------------ in embeddings
def test_relabelled_fixture_verifies_identically():
    """AC1 (tests/data/d4) with its inner code relabelled by a random permutation: same escape, f, harm counts"""
    e = Embedding.load(os.path.join(DATA, "d4", "AC1.json"))
    q = e.inner
    pi = tuple(np.random.default_rng(11).permutation(q.n).tolist())
    QX, QZ, LX, LZ = relabel(q, pi)
    c = fm(QX, QZ, LX, LZ)
    assert c.name == q.name
    copies = []
    for cp in e.copies:
        new = [0] * q.n
        for p, h in enumerate(cp):
            new[pi[p]] = h
        copies.append(new)
    e2 = Embedding(e.host, c, copies, e.zero, e.plus, e.bell, e.ghz_x, e.ghz_z, e.readouts_x, e.readouts_z,
                   distance=e.distance, detectors=e.detectors)
    r, r2 = verify(e), verify(e2)
    assert r.ok and r2.ok
    assert r.escape == r2.escape and r.spectators == r2.spectators and r.harm_counts == r2.harm_counts
    # schema /2 round trip of the custom-labelled embedding
    e3 = embedding_from_dict(json.loads(json.dumps(embedding_to_dict(e2))))
    assert e3.inner.labels == c.labels and set(e3.inner.automorphisms) == set(c.automorphisms)


@pytest.mark.slow
def test_custom_code_found_end_to_end():
    """a relabelled Steane code given by supports, found in tri27 by SAT (about 1 s) and verified"""
    from embedfind import Budget, Resources, find_embedding
    QX, QZ, LX, LZ = relabel(steane(), PI7)
    c = fm(QX, QZ, name="steane_relabelled")
    r = find_embedding(hosts.tricycle("tri27"), c, resources=Resources(roles=frozenset({"zero", "plus", "bell"})),
                       budget=Budget(cpu_seconds=60))
    assert r.status == "found" and r.report.ok and r.embedding.inner.name == "steane_relabelled"


@pytest.mark.slow
def test_qrm15_exact_automorphisms():
    """qrm15 through from_matrices without the catalog: exact finder (about 50 s) = GL(4,2)"""
    Q = qrm15()
    c = fm(Q.QX, Q.QZ, Q.LX, Q.LZ, match_catalog=False)
    assert len(c.automorphisms) == 20160 and c.automorphisms_complete
    assert set(c.automorphisms) == set(Q.automorphisms)


def test_check_spec_given_is_verified():
    S = steane()
    c = fm(S.QX, S.QZ, check=CheckSpec("transversal_HXY", True), match_catalog=False, automorphisms=None)
    assert c.check.kind == "transversal_HXY"
    assert fm(S.QX, S.QZ, check="none", automorphisms=None, match_catalog=False).check.kind == "none"
    U = usc13()
    f = fm(U.QX, U.QZ, U.LX, U.LZ, fold=U.check.fold, match_catalog=False, automorphisms=None)
    assert f.check.fold == U.check.fold
    with pytest.raises(ValueError, match="requested check 'fold_HXY' failed"):
        fm(U.QX, U.QZ, U.LX, U.LZ, fold=tuple(range(13)), match_catalog=False, automorphisms=None)


def test_custom_code_plots(tmp_path):
    """relabelled AC1 with coords (coordinate diagram) and without coords (generic circle)"""
    pytest.importorskip("matplotlib").use("Agg")
    from embedfind.plot import plot_embedding
    e = Embedding.load(os.path.join(DATA, "d4", "AC1.json"))
    q = e.inner
    for coords in (q.coords, None):
        c = fm(q.QX, q.QZ, q.LX, q.LZ, name="mycode", coords=coords, match_catalog=False, automorphisms=None)
        e2 = Embedding(e.host, c, e.copies, e.zero, e.plus, e.bell, e.ghz_x, e.ghz_z, distance=e.distance)
        out = tmp_path / ("f%d.png" % (coords is None))
        fig = plot_embedding(e2)
        fig.savefig(str(out))
        import matplotlib.pyplot as plt
        plt.close(fig)
        assert out.stat().st_size > 1000
