import numpy as np
import pytest

from embedfind import Automorphism, Code, gf2, hosts, inner_codes
from embedfind.codes.bb import BBCode
from embedfind.symmetry import is_automorphism


@pytest.mark.parametrize("name", hosts.names())
def test_catalog_n_k(name):
    c = hosts.host(name)
    pub = hosts.PUBLISHED[name]
    assert (c.n, c.k) == pub[:2]
    LX, LZ = c.logical_basis()
    assert np.array_equal((LX.astype(int) @ LZ.T) % 2, np.eye(c.k, dtype=int))
    assert not ((c.HZ.astype(int) @ LX.T) % 2).any() and not ((c.HX.astype(int) @ LZ.T) % 2).any()
    assert c.fingerprint() == hosts.host(name).fingerprint()


BB_NAMES = [n for n in hosts.names() if not n.startswith(("tri", "q5", "q7"))]


@pytest.mark.parametrize("name", BB_NAMES)
def test_bb_standard_relabelling(name):
    """for every BB host: internal (a,b) -> standard (-a,-b) maps
    our H_X, H_Z onto Bravyi's matrices row by row and column by column; supports = monomial arithmetic."""
    c = hosts.host(name)
    SX, SZ = c.std_matrices()
    cp = np.array([c.std_index(q) for q in range(c.n)])
    rp = np.array([c.std_check_index(r) for r in range(c.nG)])
    assert sorted(cp) == list(range(c.n)) and sorted(rp) == list(range(c.nG))
    for H, S in ((c.HX, SX), (c.HZ, SZ)):
        P = np.zeros_like(S)
        P[np.ix_(rp, cp)] = H
        assert np.array_equal(P, S)
    for typ, H in (("X", c.HX), ("Z", c.HZ)):
        for r in range(c.nG):
            a, b = divmod(c.std_check_index(r), c.m)
            ours = sorted(c.qubit_name(int(q), naming="standard") for q in np.flatnonzero(H[r]))
            assert ours == c.std_support(typ, a, b)
    for q in range(c.n):
        assert c.qubit_from_name(c.qubit_name(q)) == q
        assert c.qubit_from_name(c.qubit_name(q, "internal"), "internal") == q


def test_bb72_named_example():
    """bb.py docstring: internal X14 = {L12 L13 L44 R04 R11 R54} -> standard X52 = {L54 L53 L22 R02 R55 R12}"""
    c = hosts.bb72("standard")
    r = 6 * 1 + 4
    assert c.check_name("X", r) == "X52" and c.check_name("X", r, "internal") == "X14"
    sup = np.flatnonzero(c.HX[r])
    assert sorted(c.qubit_name(int(q), "internal") for q in sup) == sorted("L12 L13 L44 R04 R11 R54".split())
    assert sorted(c.qubit_name(int(q)) for q in sup) == sorted("L54 L53 L22 R02 R55 R12".split())
    assert c.qubit_name(5) == "L01" and c.qubit_name(5, "internal") == "L05"


def test_bb72_paper_names():
    """default BB72 names (a = 1 + x + x^-1 y^3, b = 1 + y + x^3 y^-1): standard X52 above is X41 = L (4,1) + {(0,0),
    (1,0), (-1,3)} and R (4,1) + {(0,0), (0,1), (3,-1)}; names read L00..L55 / R00..R55 row by row"""
    c, std = hosts.bb72(), hosts.bb72("standard")
    r = 6 * 1 + 4
    assert c.naming == "paper" and c.check_name("X", r) == "X41"
    assert sorted(c.qubit_name(int(q)) for q in np.flatnonzero(c.HX[r])) == sorted("L41 L51 L34 R41 R42 R10".split())
    assert std.qubit_name(5) == "L01" and c.qubit_name(5) == "R55"
    assert all(c.qubit_from_name(c.qubit_name(q)) == q for q in range(72))
    from embedfind.plot.layout import layout
    pos = layout(c)["qubits"]
    rows = sorted(range(72), key=lambda q: (pos[q][1], pos[q][0]))
    assert [c.qubit_name(q) for q in rows] == ["%s%d%d" % (s_, i, j) for i in range(6) for s_ in "LR" for j in range(6)]
    with pytest.raises(ValueError):
        hosts.bb("bb90", naming="paper")


def test_large_bb_names():
    c = hosts.gross()
    assert c.qubit_name(0) == "L(0,0)" and c.qubit_from_name("R(11,5)") == c.index("R", 1, 1)


def test_sd48_self_dual():
    for x in "abcde":
        c = hosts.sd48(x)
        assert np.array_equal(c.HX, c.HZ)
        assert (c.HX.sum(1) == 8).all() and (c.HX.sum(0) == 4).all()
    c = hosts.sd48("e")
    assert c.A == ((0, 0), (0, 1), (1, 3), (1, 5)) and c.B == ((0, 0), (0, 7), (2, 5), (2, 3))  # the published sd48e polynomials


def test_tricycle_sign_convention():
    """X check α acts on sector-I qubit α + g for every term g of a (read from regmat)"""
    c = hosts.tricycle("tri27")
    for alpha in range(c.nG):
        s, al = c.coords(alpha)
        supI = {int(q) for q in np.flatnonzero(c.HX[alpha]) if q < c.nG}
        want = {c.index(0, tuple(al[i] + g[i] for i in range(3))) for g in c.a}
        assert supI == want
    assert is_automorphism(c.translation((1, 2, 0)), c.HX, c.HZ)


def _bb_translation(c, t0, t1):
    return [c.index(c.coords(q)[0], c.coords(q)[1][0] + t0, c.coords(q)[1][1] + t1) for q in range(c.n)]


def test_translations_logical_action():
    """exact statements: in BB72 no non-identity translation acts trivially on the logicals;
    in gross only the identity and x^6 do; in the 2-2-2 tricycle codes every translation does."""
    c = hosts.bb72()
    triv = [(a, b) for a in range(6) for b in range(6) if Automorphism(_bb_translation(c, a, b)).acts_trivially_on_logicals(c)]
    assert triv == [(0, 0)]
    g = Automorphism(_bb_translation(c, 1, 0))
    assert g.is_automorphism_of(c) and g.order == 6 and g.fixed_points == 0
    c = hosts.gross()
    triv = [(a, b) for a in range(12) for b in range(6) if Automorphism(_bb_translation(c, a, b)).acts_trivially_on_logicals(c)]
    assert triv == [(0, 0), (6, 0)]
    t = hosts.tricycle("tri27")
    assert all(Automorphism(t.translation((a, b, 0))).acts_trivially_on_logicals(t) for a in range(3) for b in range(3))


def test_generic_code_and_errors():
    with pytest.raises(ValueError):
        Code([[1, 0]], [[1, 0]])
    c = Code([[1, 1, 1, 1]], [[1, 1, 1, 1]], name="422")
    assert (c.n, c.k) == (4, 2) and c.distance() == (2, 2)
    with pytest.raises(ValueError):
        c.HX[0, 0] = 0


def test_small_distances_exact():
    assert hosts.tricycle("tri27").distance() == (6, 3)
    assert hosts.sd48("e").distance() == (6, 6)


@pytest.mark.slow
def test_bb72_distance_exact():
    assert hosts.bb72().distance() == (6, 6)


@pytest.mark.parametrize("f", ["steane", "usc13", "rsc9", "qrm15"])
def test_inner_codes(f):
    q = inner_codes.by_name(f)
    assert min(q.exact_distance()) == q.d
    for s in q.automorphisms[:500]:
        for M in (q.QX, q.QZ):
            P = np.zeros_like(M)
            P[:, list(s)] = M
            assert gf2.rank(np.vstack([M, P])) == gf2.rank(M)
    QX, QZ, LX, LZ = q.multi(3)
    assert QX.shape == (3 * len(q.QX), 3 * q.n) and np.array_equal((LX.astype(int) @ LZ.T) % 2, np.eye(3, dtype=int))


def test_inner_aut_group_orders():
    """|Aut| of Steane = |GL(3,2)| = 168; qrm15 Aut = GL(4,2) (20160), built directly; the generic finder agrees on
    Steane; usc13 type-preserving Aut has order 4 (computed); rsc9 32 (computed)."""
    assert len(inner_codes.steane().automorphisms) == 168
    assert len(inner_codes.qrm15().automorphisms) == 20160
    assert len(inner_codes.usc13().automorphisms) == 4
    assert len(inner_codes.rsc9().automorphisms) == 32
    q = inner_codes.steane()
    assert inner_codes.inner_automorphisms(q.QX, q.QZ) == list(q.automorphisms)
    u = inner_codes.usc13()
    duals = inner_codes.inner_automorphisms(u.QX, u.QZ, dual=True)
    assert len(duals) >= 1          # e.g. the diagonal reflection (fold) exchanges X and Z checks


@pytest.mark.slow
def test_qrm15_generic_finder_equals_gl42():
    q = inner_codes.qrm15()
    assert inner_codes.inner_automorphisms(q.QX, q.QZ) == list(q.automorphisms)


def test_inner_labels_and_faces():
    s = inner_codes.steane()
    faces = [sorted(int(p) + 1 for p in np.flatnonzero(r)) for r in s.QX]
    assert faces == [[1, 3, 5, 7], [2, 3, 6, 7], [4, 5, 6, 7]]
    u = inner_codes.usc13()
    assert [int(p) for p in np.flatnonzero(u.LX[0])] == [0, 1, 2] and [int(p) for p in np.flatnonzero(u.LZ[0])] == [0, 5, 10]
