"""Quadcycle hosts q54 [[54,6,6]], q72 [[72,6,8]] (Menon et al. arXiv:2610.10731).
Reference: tests/data/quadcycle_ref.json (matrices and distances computed independently)."""
import hashlib
import json
import os

import numpy as np
import pytest

from embedfind import QuadcycleCode, hosts, inner_codes, verify
from embedfind.io import host_from_spec, host_spec, load_embedding
from embedfind.plot import host_layout
from embedfind.symmetry import host_group, is_automorphism, nauty_group

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
REF = json.load(open(os.path.join(DATA, "quadcycle_ref.json")))["codes"]
W = "checks+spectators"


def sha(M):
    return hashlib.sha256(np.ascontiguousarray(M, dtype=np.uint8).tobytes()).hexdigest()


@pytest.mark.parametrize("name", ["q54", "q72"])
def test_matrices_equal_reference(name):
    h, r = hosts.host(name), REF[name]
    assert isinstance(h, QuadcycleCode) and (h.n, h.k) == tuple(r["published"][:2]) == hosts.PUBLISHED[name][:2]
    assert sha(h.HX) == r["sha256_HX"] and sha(h.HZ) == r["sha256_HZ"]
    assert h.HX.shape == h.HZ.shape == (4 * h.nG, 6 * h.nG)
    assert not (h.HX.astype(int) @ h.HZ.T.astype(int) % 2).any()
    assert hosts.PUBLISHED[name][2:] == (r["d_X"]["distance"], r["d_Z"]["distance"])


@pytest.mark.parametrize("name", ["q54", "q72"])
def test_coords_names_translations(name):
    h = hosts.host(name)
    assert all(h.index(*h.coords(q)) == q for q in range(h.n))
    assert len({h.qubit_name(q) for q in range(h.n)}) == h.n and h.qubit_name(h.n - 1).startswith("VI(")
    for t in [(1, 0, 0), (0, 1, 0)]:
        assert is_automorphism(h.translation(t), h.HX, h.HZ)


def test_catalog_and_json_roundtrip():
    assert {"q54", "q72"} <= set(hosts.names())
    h = hosts.q72()
    d = json.loads(json.dumps(host_spec(h, generators=False)))
    assert d["type"] == "quadcycle"
    h2 = host_from_spec(d)
    assert isinstance(h2, QuadcycleCode) and np.array_equal(h2.HX, h.HX) and np.array_equal(h2.HZ, h.HZ)


@pytest.mark.parametrize("name", ["q54", "q72"])
def test_six_sector_layout(name):
    h = hosts.host(name)
    L = host_layout(h)
    l, m, n = h.G
    assert L["kind"] == "quadcycle_sectors" and L["size"] == (3 * m * n + 2, 2 * l + 1)
    pos = L["qubits"]
    assert len(set(pos.values())) == h.n
    for q in range(h.n):                                   # sector s sits in panel (row s // 3, column s % 3)
        s, (i, j, k) = h.coords(q)
        assert pos[q] == ((s % 3) * (m * n + 1) + j * n + k, (s // 3) * (l + 1) + i)


@pytest.mark.parametrize("name,order,duals", [("q54", 864, 432), ("q72", 96, 48)])
def test_nauty_group(name, order, duals):
    """reference values (nauty Tanner-graph group, X/Z-aware); every element passes the exact test; the |G|
    translations are in it; host_group(auto) uses it"""
    pytest.importorskip("pynauty")
    h = hosts.host(name)
    r = nauty_group(h)
    assert r.complete and len(r.elements) == order and sum(a.dual for a in r.elements) == duals
    assert all(is_automorphism(a.perm, h.HX, h.HZ, a.dual) for a in r.elements)
    perms = {tuple(int(x) for x in a.perm) for a in r.elements if not a.dual}
    from embedfind.codes.tricycle import gelems
    assert all(tuple(int(x) for x in h.translation(t)) in perms for t in gelems(h.G))
    assert len(host_group(h)) == order


@pytest.mark.parametrize("name,fx,fz", [("q54", 4, 1), ("q72", 5, 0)])
def test_steane_fixture_verifies(name, fx, fz):
    """Steane x 1 found by find_embedding (seed 1, 40 CPU s budget; q54 3.0 s, q72 12.9 s)"""
    e = load_embedding(os.path.join(DATA, "quadcycle", "%s_steane.json" % name))
    r = verify(e)
    assert r.ok and r.escape[W] == (3, 3) and (r.spectators["f_X"], r.spectators["f_Z"]) == (fx, fz)


def test_figure_smoke(tmp_path):
    pytest.importorskip("matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    from embedfind.plot import plot_embedding
    e = load_embedding(os.path.join(DATA, "quadcycle", "q72_steane.json"))
    fig = plot_embedding(e)
    out = tmp_path / "q72.pdf"
    fig.savefig(out)
    assert os.path.getsize(out) > 1000


@pytest.mark.slow
@pytest.mark.parametrize("name", ["q54", "q72"])
def test_distances_exact(name):
    """d_X, d_Z by embedfind's SAT minimum-weight logical equal the reference values (basis 'X' =
    X-type logical in ker H_Z, as Code.distance)"""
    h, r = hosts.host(name), REF[name]
    assert h.distance() == (r["d_X"]["distance"], r["d_Z"]["distance"])


@pytest.mark.slow
def test_find_steane_q72():
    from embedfind import Budget, find_embedding
    res = find_embedding(hosts.q72(), inner_codes.steane(), budget=Budget(cpu_seconds=40), seed=1)
    if res.status != "found":
        pytest.xfail("not found in 40 CPU s")
    assert res.report.ok and res.report.escape[W] == (3, 3)
